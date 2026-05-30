"""MuseTalk 1.5 lip-sync engine.

We drive MuseTalk's stock ``scripts.inference`` as a subprocess (via our
``run_inference.py`` launcher in the repo root) rather than importing its
internals. Rationale: the upstream inference path is a script, not a stable
library API; shelling out uses their exact, tested code and keeps our coupling
to a single CLI contract. The trade-off — models reload per job — is documented
in the README as a known limitation (realtime_inference + a warm model server
is the future optimization).

Landmark detection is handled by our ONNX-DWPose patch (see patches/), so the
container needs no mmcv/mmpose.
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


class MuseTalkEngine(LipSyncEngine):
    name = "musetalk"

    def __init__(self) -> None:
        self.repo = Path(settings.musetalk_repo_dir)
        self.models = self.repo / "models"
        self.unet = self.models / "musetalkV15" / "unet.pth"
        self.unet_config = self.models / "musetalkV15" / "musetalk.json"
        self.whisper_dir = self.models / "whisper"
        self.det_onnx = self.models / "dwpose" / "yolox_l.onnx"
        self.pose_onnx = self.models / "dwpose" / "dw-ll_ucoco_384.onnx"
        self.sd_vae = self.models / "sd-vae" / "diffusion_pytorch_model.bin"
        self.sd_vae_cfg = self.models / "sd-vae" / "config.json"
        self.faceparse = self.models / "face-parse-bisent" / "79999_iter.pth"
        self.resnet18 = self.models / "face-parse-bisent" / "resnet18-5c106cde.pth"
        self.launcher = self.repo / "run_inference.py"

    def warmup(self) -> None:
        # Subprocess engine can't keep models warm; we only fail fast on a
        # broken install so jobs don't die one-by-one with cryptic errors.
        required = [
            self.launcher, self.unet, self.unet_config, self.whisper_dir,
            self.det_onnx, self.pose_onnx, self.sd_vae, self.sd_vae_cfg,
            self.faceparse, self.resnet18,
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise RuntimeError(
                "MuseTalk install incomplete — missing:\n  " + "\n  ".join(missing)
                + "\nRun scripts/download_models.sh inside the image."
            )
        log.info("MuseTalk engine ready (repo=%s)", self.repo)

    def _ensure_even_dims(self, avatar_path, workdir, jlog):
        """Normalize an avatar to even W/H so libx264 (yuv420p) can encode the
        MuseTalk output, which is rendered at the avatar's native resolution."""
        suffix = avatar_path.suffix.lower()
        if suffix in IMAGE_EXTS:
            return self._ensure_even_image(avatar_path, workdir, jlog)
        if suffix in VIDEO_EXTS:
            return self._ensure_even_video(avatar_path, workdir, jlog)
        return avatar_path

    def _ensure_even_image(self, avatar_path, workdir, jlog):
        import cv2

        img = cv2.imread(str(avatar_path))
        if img is None:
            return avatar_path
        h, w = img.shape[:2]
        nh, nw = h - (h % 2), w - (w % 2)
        if (nh, nw) == (h, w):
            return avatar_path
        norm = workdir / f"avatar_even{avatar_path.suffix.lower()}"
        cv2.imwrite(str(norm), img[:nh, :nw])
        jlog.info("normalized avatar %dx%d -> %dx%d (even dims for libx264)", w, h, nw, nh)
        return norm

    def _ensure_even_video(self, avatar_path, workdir, jlog):
        """Re-encode a video avatar to even W/H only when needed. A still-photo
        idle loop (R1) is already even, so the common path is a cheap probe."""
        import cv2

        cap = cv2.VideoCapture(str(avatar_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w > 0 and h > 0 and w % 2 == 0 and h % 2 == 0:
            return avatar_path
        norm = workdir / "avatar_even.mp4"
        # scale=trunc(.../2)*2 rounds each dimension down to even; -an drops the
        # source audio (our TTS track is muxed in by MuseTalk downstream).
        cmd = [
            "ffmpeg", "-y", "-i", str(avatar_path),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(norm),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        jlog.info("normalized video avatar %dx%d -> even dims for libx264", w, h)
        return norm

    def generate(
        self, *, avatar_path, audio_path, out_path, fps, job_id=None,
        expression_scale=None, still_mode=None, preprocess=None,  # F6/R7: ignored under MuseTalk
    ):
        jlog = get_logger(__name__, job_id)
        # MUST be absolute: the subprocess runs with cwd=/opt/MuseTalk, but this
        # work tree lives under /app/data (the data volume). Relative paths would
        # resolve against the repo and the config would not be found.
        workdir = (settings.video_dir / f"_work_{job_id}").resolve()
        result_dir = workdir / "results"
        result_dir.mkdir(parents=True, exist_ok=True)

        # libx264 (yuv420p) requires even W/H. MuseTalk outputs at the avatar's
        # original resolution, so an odd-sized image/upload breaks the encoder.
        avatar_path = self._ensure_even_dims(Path(avatar_path), workdir, jlog)

        result_name = f"{job_id}.mp4"
        config_path = workdir / "task.yaml"
        config_path.write_text(
            "task_0:\n"
            f'  video_path: "{Path(avatar_path).resolve()}"\n'
            f'  audio_path: "{Path(audio_path).resolve()}"\n'
            f'  result_name: "{result_name}"\n',
            encoding="utf-8",
        )

        cmd = [
            "python", str(self.launcher),
            "--version", "v15",
            "--inference_config", str(config_path),
            "--result_dir", str(result_dir),
            "--unet_model_path", "models/musetalkV15/unet.pth",
            "--unet_config", "models/musetalkV15/musetalk.json",
            "--whisper_dir", "models/whisper",
            "--fps", str(fps),
            "--batch_size", str(settings.musetalk_batch_size),
            "--gpu_id", "0",
        ]
        if settings.use_float16:
            cmd.append("--use_float16")

        env = {
            **os.environ,
            "DWPOSE_DET_ONNX": str(self.det_onnx.resolve()),
            "DWPOSE_POSE_ONNX": str(self.pose_onnx.resolve()),
            # Whisper feature-extractor is loaded from the local dir; stay offline.
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }

        jlog.info("musetalk: running inference (fps=%d, fp16=%s)", fps, settings.use_float16)
        proc = subprocess.run(
            cmd, cwd=str(self.repo), env=env,
            capture_output=True, text=True, timeout=INFERENCE_TIMEOUT_SEC,
        )
        # The upstream script raises a benign NameError during cleanup for
        # single-image inputs *after* writing the mp4 — so we trust the output
        # file, not the return code. Tail the logs for diagnostics regardless.
        produced = result_dir / "v15" / result_name
        if not produced.exists() or produced.stat().st_size == 0:
            # scripts.inference swallows ALL per-task exceptions and exits 0, so
            # surface the meaningful lines (errors/tracebacks) ahead of tqdm noise.
            combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            signal = "\n".join(
                ln for ln in combined.splitlines()
                if any(k in ln for k in ("Error occurred during processing", "Traceback", "Error", "error"))
            )[-1500:]
            tail = combined[-1500:]
            shutil.rmtree(workdir, ignore_errors=True)
            raise RuntimeError(
                f"MuseTalk produced no output (subprocess rc={proc.returncode}).\n"
                f"Signal lines:\n{signal or '(none)'}\n--- log tail ---\n{tail}"
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(produced), str(out_path))
        shutil.rmtree(workdir, ignore_errors=True)
        jlog.info("musetalk: wrote %s", out_path.name)
