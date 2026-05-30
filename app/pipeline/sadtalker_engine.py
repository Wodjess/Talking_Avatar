"""SadTalker full-head-animation engine (R4).

SadTalker (Apache-2.0) turns ONE portrait + an audio track into a talking head
with natural head pose, blinks and expression — a different beast from MuseTalk
(which only moves the mouth over a supplied head). It therefore REPLACES MuseTalk
and bypasses the R1 idle-loop (it animates the still portrait itself); the
pipeline routes accordingly.

Like MuseTalk and XTTS we drive it via subprocess, for two reasons:
  * Dependency isolation — SadTalker pins older deps (face-alignment 1.3.5,
    librosa 0.9.2, basicsr 1.4.2, kornia 0.6.8, scikit-image 0.19.3) that would
    clobber the MuseTalk-validated stack if installed system-wide. They live in
    an isolated venv (``settings.sadtalker_venv_python``) built
    --system-site-packages so it SHARES the cu128 torch (no second torch) while
    its unique deps shadow only inside that interpreter.
  * Per-job VRAM bound — the model loads and frees per clip (~4-6 GB) rather than
    sitting resident alongside other GPU workloads sharing the host.

The launcher ``scripts/sadtalker_infer.py`` runs SadTalker's stock ``inference.py``
unedited (it just monkeypatches ``torch.load`` for the torch>=2.6 ``weights_only``
default and shims basicsr's removed ``functional_tensor`` import), so our coupling
is a single CLI contract — same philosophy as the MuseTalk launcher.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from ..catalog import IMAGE_EXTS, VIDEO_EXTS
from ..config import settings
from ..logging_conf import get_logger
from .lipsync import LipSyncEngine

log = get_logger(__name__)

INFERENCE_TIMEOUT_SEC = 1800


def _safe_log_path(p: str) -> str:
    """Escape operator-supplied path strings before they enter log records or
    error messages (defense-in-depth, mirroring R5's `printf '%q'` discipline
    for SADTALKER_ENHANCER in worker-entrypoint.sh).  A path with embedded
    newlines / ANSI / control bytes could split records or hijack a `tail -f`
    session; `unicode_escape` keeps the value human-readable while neutralising
    those bytes. Returns ``'off'`` for an empty value so log lines stay tidy."""
    if not p:
        return "off"
    return p.encode("unicode_escape").decode("ascii")


class SadTalkerEngine(LipSyncEngine):
    name = "sadtalker"

    def __init__(self) -> None:
        self.repo = Path(settings.sadtalker_repo_dir)
        self.venv_python = Path(settings.sadtalker_venv_python)
        self.launcher = Path(settings.sadtalker_infer_script)
        self.checkpoints = self.repo / "checkpoints"
        size = settings.sadtalker_size
        self.core_ckpt = self.checkpoints / f"SadTalker_V0.0.2_{size}.safetensors"
        # SadTalker selects the mapping net by preprocess ('full'/'extfull' ->
        # 00109, else 00229). The download fetches BOTH, so require both here
        # rather than guess which preprocess a future deploy uses (else a
        # crop-mode deploy could pass warmup then die mid-job).
        self.mappings = [
            self.checkpoints / "mapping_00109-model.pth.tar",
            self.checkpoints / "mapping_00229-model.pth.tar",
        ]
        # R6.a: resolved at warmup, reused in generate() — see O7. Computed
        # lazily here as None; set to an absolute resolved Path or kept None
        # when the env is empty.
        self._ref_eyeblink: Path | None = None

    def warmup(self) -> None:
        # Subprocess engine can't keep models warm; fail fast on a broken install
        # so jobs don't die one-by-one with cryptic errors (mirrors MuseTalk).
        # SadTalker's built-in --enhancer (gfpgan/RestoreFormer) is intentionally
        # NOT provisioned (its weights aren't baked) — the orthogonal R2 UPSCALE
        # stage handles sharpening. Reject it loudly so it can't trigger a silent
        # mid-job weight fetch on the shared prod GPU.
        if settings.sadtalker_enhancer:
            raise RuntimeError(
                f"SADTALKER_ENHANCER={settings.sadtalker_enhancer!r} is unsupported: "
                "its weights are not provisioned in the image. Leave it empty and use "
                "UPSCALE=gfpgan (R2) for face restoration instead."
            )
        required = [
            self.venv_python, self.launcher, self.repo / "inference.py",
            self.core_ckpt, *self.mappings,
        ]
        # R6.a: resolve the ref_eyeblink path ONCE at warmup, cache it on the
        # engine, and reuse the SAME Path in generate() — so a symlink swap
        # mid-deploy or a CWD change between warmup and the per-job subprocess
        # can't make the validated-at-warmup file differ from the one fed to
        # SadTalker (O7/S3/C4). Empty env disables — leave `_ref_eyeblink` None.
        if settings.sadtalker_ref_eyeblink:
            resolved = Path(settings.sadtalker_ref_eyeblink).resolve()
            self._ref_eyeblink = resolved
            required.append(resolved)
        else:
            self._ref_eyeblink = None
        # Sanitise operator-supplied path bytes before they enter the error /
        # log surface (S1/S4). `unicode_escape` keeps the value readable but
        # neutralises newlines / ANSI / control bytes that could split log
        # records — same defense as R5's bash `printf '%q'` for SADTALKER_ENHANCER.
        missing = [_safe_log_path(str(p)) for p in required if not p.exists()]
        if missing:
            raise RuntimeError(
                "SadTalker install incomplete — missing:\n  " + "\n  ".join(missing)
                + "\n(image build + scripts/download_sadtalker.sh, gated on "
                "LIPSYNC_ENGINE=sadtalker)"
            )
        log.info(
            "SadTalker engine ready (repo=%s, size=%d, ref_eyeblink=%s)",
            self.repo, settings.sadtalker_size,
            _safe_log_path(str(self._ref_eyeblink) if self._ref_eyeblink else ""),
        )

    def _prepare_source(self, avatar_path: Path, workdir: Path, jlog) -> Path:
        """SadTalker needs a single IMAGE. Extract frame 0 from a video avatar,
        and normalise to even W/H so the (preprocess=full) output, which mirrors
        the source size, encodes cleanly and feeds the R2 even-dim restore stage."""
        import cv2

        suffix = avatar_path.suffix.lower()
        if suffix in VIDEO_EXTS:
            cap = cv2.VideoCapture(str(avatar_path))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                raise RuntimeError(f"could not read a frame from video avatar {avatar_path.name}")
            jlog.info("sadtalker: extracted frame 0 from video avatar %s", avatar_path.name)
        elif suffix in IMAGE_EXTS:
            frame = cv2.imread(str(avatar_path))
            if frame is None:
                raise RuntimeError(f"could not read image avatar {avatar_path.name}")
        else:
            raise RuntimeError(f"unsupported avatar type for SadTalker: {suffix}")

        h, w = frame.shape[:2]
        nh, nw = h - (h % 2), w - (w % 2)
        src = workdir / "source.png"
        cv2.imwrite(str(src), frame[:nh, :nw])
        return src

    # SadTalker output fps is pinned to 25 (audio2coeff at 25 Hz). The pipeline
    # always passes video_fps (default 25), so this matches today; if a future
    # deploy ever bumps video_fps, MuseTalk would honour it but SadTalker
    # silently won't — we only info-log the mismatch.
    _SIGNAL_KEYS = (
        "No face is detected", "Can't get the coeffs", "Can't detect",
        "Error", "Traceback", "Exception",
    )

    def generate(
        self, *, avatar_path, audio_path, out_path, fps, job_id=None,
        expression_scale=None, still_mode=None, preprocess=None,
    ):
        jlog = get_logger(__name__, job_id)
        if fps != settings.video_fps:
            jlog.info("sadtalker renders at a fixed 25 fps; ignoring fps=%d", fps)
        # F6 — per-job overrides win; fall back to settings. Re-clamp at the
        # engine boundary so a corrupt Redis value can't slip past the API's
        # Pydantic Field bounds (S2/O8 pattern from R6 idle_padding clamp).
        # F6-COR-4/SEC-1: ONLY clamp the override path. The settings path
        # carries an operator-controlled value bounded at (0, 3] by config.py
        # — silently clamping to [0.5, 2.5] there would surprise operators
        # who set SADTALKER_EXPRESSION_SCALE=2.8 (legal env) and find renders
        # silently rendered at 2.5. The schema cap on the API path is the
        # public contract; the env path is the operator's.
        if expression_scale is None:
            resolved_expr = float(settings.sadtalker_expression_scale)
        else:
            try:
                candidate = float(expression_scale)
            except (TypeError, ValueError):
                candidate = float(settings.sadtalker_expression_scale)
            # F6-SEC-5: a tampered Redis value carrying "nan"/"inf" passes
            # float() but propagates through max/min as nan. Drop to the env
            # default explicitly.
            import math
            if not math.isfinite(candidate):
                candidate = float(settings.sadtalker_expression_scale)
            # Bounds mirror schemas.GenerateRequest.expression_scale (0.5-2.5).
            resolved_expr = max(0.5, min(2.5, candidate))
        if still_mode is None:
            resolved_still = bool(settings.sadtalker_still)
        else:
            resolved_still = bool(still_mode)
        # F6-COR-3: preprocess is persisted on the job hash (was settings-live).
        # Allow override; fall back to settings when not passed (e.g. unit tests
        # invoking the engine directly without going through pipeline).
        if preprocess is None or not str(preprocess).strip():
            resolved_preprocess = settings.sadtalker_preprocess
        else:
            resolved_preprocess = str(preprocess).strip().lower()

        # MUST be absolute: SadTalker's inference.py runs with cwd=/opt/SadTalker
        # (relative ./checkpoints, ./src/config), but this work tree lives under
        # /app/data (the data volume).
        workdir = (settings.video_dir / f"_sadwork_{job_id}").resolve()
        if workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
        workdir.mkdir(parents=True, exist_ok=True)

        # try/finally so any failure (unreadable avatar, TimeoutExpired, no
        # output) cleans the per-job render dir — otherwise the data volume
        # accumulates _sadwork_* until the next entrypoint orphan-sweep.
        try:
            source = self._prepare_source(Path(avatar_path), workdir, jlog)

            cmd = [
                str(self.venv_python), str(self.launcher),
                "--driven_audio", str(Path(audio_path).resolve()),
                "--source_image", str(source.resolve()),
                "--result_dir", str(workdir),
                "--size", str(settings.sadtalker_size),
                "--preprocess", resolved_preprocess,
                "--expression_scale", f"{resolved_expr:.4f}",
                "--batch_size", str(settings.sadtalker_batch_size),
            ]
            if resolved_still:
                cmd.append("--still")
            if settings.sadtalker_enhancer:
                cmd += ["--enhancer", settings.sadtalker_enhancer]
            # R6.a: SadTalker's native --ref_eyeblink consumes a short reference
            # video and locks the output's blink cadence to it, giving an
            # even/deterministic rhythm instead of whatever expression_scale
            # rolls. The path is settings-live (mirrors expression_scale: the
            # request_hash captures the value at create-time, the engine reads
            # it live at generate-time — a flip mid-TTL races symmetrically
            # with expression_scale). We use `self._ref_eyeblink` cached at
            # warmup so a symlink swap / CWD change can't split the validated
            # path from the rendered one (O7/S3/C4). Test paths instantiate the
            # engine without going through the factory's warmup; lazy-resolve
            # the live setting then so existing tests keep passing — the
            # production path (`lipsync.get_engine`) always warms before
            # generate, so the cache wins there.
            ref = self._ref_eyeblink
            if ref is None and settings.sadtalker_ref_eyeblink:
                ref = Path(settings.sadtalker_ref_eyeblink).resolve()
            if ref is not None:
                cmd += ["--ref_eyeblink", str(ref)]
            if settings.device != "cuda":
                cmd.append("--cpu")

            env = {
                **os.environ,
                # The launcher chdir's to the repo and runpy's inference.py; tell
                # it where the repo is (default matches settings).
                "SADTALKER_REPO": str(self.repo),
                # SadTalker's crop/landmark step uses facexlib (retinaface_resnet50
                # + awing_fan); those weights are BAKED into facexlib's weights
                # dir at build time, so no runtime fetch is needed. HF/transformers
                # offline flags are belt-and-suspenders (SadTalker loads no HF
                # models on the safetensors path).
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }

            jlog.info(
                "sadtalker: running inference (size=%d, preprocess=%s, still=%s, expr=%.2f, enhancer=%s)",
                settings.sadtalker_size, resolved_preprocess,
                resolved_still, resolved_expr,
                settings.sadtalker_enhancer or "off",
            )
            proc = subprocess.run(
                cmd, capture_output=True, text=True, env=env,
                timeout=INFERENCE_TIMEOUT_SEC,
            )

            # SadTalker writes one final mp4 (result_dir/<timestamp>.mp4) into
            # this job's private workdir. Trust the output file over the return
            # code and pick the produced mp4 (exactly one, this dir is per-job).
            produced = sorted(
                workdir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            if not produced or produced[0].stat().st_size == 0:
                combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
                # Anchor signal lines on SadTalker's actual failure markers (its
                # dominant real failure — "No face is detected" / "Can't get the
                # coeffs" — carries NONE of the generic Error/Traceback keys).
                # Cap to the last ~20 matched lines so the surfaced signal is a
                # coherent trace, not a mid-line tail.
                matched = [
                    ln for ln in combined.splitlines()
                    if any(k in ln for k in self._SIGNAL_KEYS)
                ]
                signal = "\n".join(matched[-20:])
                tail = combined[-1500:]
                raise RuntimeError(
                    f"SadTalker produced no output (subprocess rc={proc.returncode}).\n"
                    f"Signal lines:\n{signal or '(none)'}\n--- log tail ---\n{tail}"
                )

            if proc.returncode != 0:
                # Output exists but the subprocess returned non-zero — surface
                # the rc so a degraded/partial render leaves a trace beyond the
                # generic 'wrote ...' line.
                jlog.warning(
                    "sadtalker: non-zero rc=%d but mp4 produced; trusting output",
                    proc.returncode,
                )

            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(produced[0]), str(out_path))
            jlog.info("sadtalker: wrote %s", out_path.name)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
