"""Application configuration, loaded from environment variables."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# --- R5: realism preset bundle ----------------------------------------------
# Bundle flag that maps to the four R1-R4 engine env vars below. Individual env
# vars still WIN — the preset only fills in defaults for keys the deploy hasn't
# explicitly set, so a `max` deploy can override one knob (e.g. TTS_ENGINE=silero)
# without restating the other three. Mirror logic lives in
# docker/worker-entrypoint.sh so the weight-fetch gates see the same resolved
# flags; tests/test_realism_preset.py pins both implementations together.
_PRESETS: dict[str, dict[str, str]] = {
    "balanced": {
        "AVATAR_MODE": "video",
        "UPSCALE": "gfpgan",
        "TTS_ENGINE": "silero",
        "LIPSYNC_ENGINE": "musetalk",
    },
    "max": {
        "AVATAR_MODE": "video",
        "UPSCALE": "gfpgan",
        "TTS_ENGINE": "xtts",
        "LIPSYNC_ENGINE": "sadtalker",
    },
}


def _apply_realism_preset() -> None:
    """Translate REALISM_PRESET into the four engine env vars BEFORE Settings() reads them.

    STRICT input contract: exact-case lowercase, NO whitespace. We deliberately
    do NOT `.strip().lower()` because the bash mirror in
    docker/worker-entrypoint.sh is also strict (a pure `case` match) — running
    Python lenient and bash strict would split-brain a deploy that types
    `REALISM_PRESET=Max` (API would boot fine; worker would FATAL).

    Idempotent (setdefault) so calling twice is a no-op and an already-set env
    wins. Reads `os.environ` only, which means non-docker dev that relies on
    pydantic's `.env`-file loading must EXPORT the var (docker-compose `env_file:`
    already injects it into the process env, so prod deploy is unaffected).
    Runs at module import (below) so the pydantic field-from-env scan picks up
    the resolved values; `tests/test_realism_preset.py` pins both implementations
    together by parity.
    """
    preset = os.environ.get("REALISM_PRESET", "")
    if not preset or preset in ("none", "off"):
        return
    if preset not in _PRESETS:
        raise ValueError(
            f"REALISM_PRESET={preset!r} unknown; valid: {sorted(_PRESETS)} or ''/none/off"
        )
    for k, v in _PRESETS[preset].items():
        os.environ.setdefault(k, v)


# Wrap the module-import call so a typo surfaces as a clear FATAL log line + a
# non-zero process exit rather than a bare Python stack-trace at uvicorn startup
# (mirrors the bash entrypoint's behaviour for the same misconfig).
try:
    _apply_realism_preset()
except ValueError as _exc:  # pragma: no cover — exercised in tests via direct call
    import sys
    print(f"[config] FATAL: {_exc}", file=sys.stderr)
    raise


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")

    # --- Infrastructure -----------------------------------------------------
    redis_url: str = "redis://redis:6379/0"
    api_base_url: str = "http://localhost:8000"
    # Public subpath when served behind a reverse proxy (e.g. "/testtask").
    # Drives the OpenAPI `servers` list so Swagger "Try it out" hits the right base.
    public_path_prefix: str = ""

    # --- Filesystem layout --------------------------------------------------
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = Field(default=Path("data"))
    assets_dir: Path = Field(default=Path("assets"))
    models_dir: Path = Field(default=Path("models"))

    # --- Compute ------------------------------------------------------------
    device: str = "cuda"  # "cuda" | "cpu"
    use_float16: bool = True

    # --- Lip-sync engine ----------------------------------------------------
    # "musetalk"   = baseline: mouth-only lip-sync over a (still or R1-idle) head.
    # "sadtalker"  = R4: audio-driven FULL head animation (pose + blink + expression)
    #                from ONE photo — a different LipSyncEngine, run in an isolated
    #                venv via subprocess. Replaces MuseTalk (and bypasses the R1
    #                idle-loop, since it animates the still portrait itself).
    # "dummy"      = no-ML static slideshow, for local API testing without a GPU.
    lipsync_engine: str = "musetalk"
    musetalk_repo_dir: Path = Field(default=Path("/opt/MuseTalk"))
    video_fps: int = 25
    musetalk_batch_size: int = 8
    # NOTE: MuseTalk v15 hard-forces bbox_shift=0 upstream, so we expose no knob.

    # --- Full head animation (R4, SadTalker) --------------------------------
    # SadTalker (Apache-2.0) generates a talking head with natural head pose +
    # blinks from a single image, driven by the TTS audio. It runs in an ISOLATED
    # venv (its pinned face-alignment/librosa/basicsr deps must not clobber the
    # MuseTalk-validated stack) via a subprocess launcher (scripts/sadtalker_infer.py)
    # that monkeypatches torch.load (weights_only) so SadTalker source stays unedited.
    sadtalker_repo_dir: Path = Field(default=Path("/opt/SadTalker"))
    sadtalker_venv_python: Path = Field(default=Path("/opt/sadtalker-venv/bin/python"))
    sadtalker_infer_script: Path = Field(default=Path("/app/scripts/sadtalker_infer.py"))
    # 256 is lighter/faster (~4 GB VRAM); 512 is sharper (~6-8 GB). We default 256
    # and let the orthogonal R2 GFPGAN stage (UPSCALE) sharpen the face, keeping
    # VRAM low alongside neighboring workloads. Switch to 512 if quality needs it.
    sadtalker_size: int = 256
    # SadTalker preprocess: full|crop|resize|extcrop|extfull. "full" pastes the
    # animated face back onto the whole portrait (preserves framing); "crop" emits
    # a tight face square.
    sadtalker_preprocess: str = "full"
    # --still REDUCES head motion (good for full-body shots). R4's whole point is
    # LIVE head pose, so default OFF; flip on if a portrait jitters.
    sadtalker_still: bool = False
    # Expression intensity (1.0 = SadTalker's default). R5 bumps the default to
    # 1.3 because at 1.0 SadTalker's micro-blinks don't dip the EAR enough for
    # eval's threshold to fire (blink count was 0/min in R4) — see Progress
    # Log §9 R5 for the measured A/B. Raise to 1.5 if a future portrait reads
    # as too dead at 1.3; the Field clamp below caps at 3.0 so a stray
    # SADTALKER_EXPRESSION_SCALE=nan or huge value can't propagate into the
    # SadTalker subprocess and crash an unrelated job.
    sadtalker_expression_scale: float = Field(default=1.3, gt=0.0, le=3.0)
    sadtalker_batch_size: int = 2
    # R6.a: deterministic blink cadence. SadTalker's native --ref_eyeblink takes
    # a short reference video and uses ITS blink timing to drive the output, so
    # the avatar blinks at a known, even rhythm instead of whatever the expression
    # scale rolls. Empty disables (default). Path is resolved once at warmup and
    # cached on the engine; a configured-but-missing file is a FATAL at worker
    # entrypoint (parallel to R5's SADTALKER_ENHANCER guard) — better than a
    # silent per-job failure when warmup runs lazily on the first SadTalker job.
    # The reference clip is BAKED into the image at /app/assets/blink_ref.mp4 by
    # scripts/bootstrap_blink_ref.sh (Apache-2.0 trim from SadTalker's stock
    # examples). Operator sets SADTALKER_REF_EYEBLINK=/app/assets/blink_ref.mp4
    # to opt in.
    sadtalker_ref_eyeblink: str = ""
    # R6.c+d: pad the TTS audio with N seconds of silence at start AND end before
    # SadTalker animates it. SadTalker drives expression from audio amplitude, so
    # silence -> idle frames with a slack mouth, organic blinks and slow head
    # pose -> the avatar feels alive at clip start/end instead of snapping in/out
    # of speech. ONLY applied when the persisted lip-sync engine is sadtalker
    # (MuseTalk would freeze the mouth on silence; pipeline.py gates this). 0
    # disables. VALIDATED to [0, 3] by pydantic Field — out-of-range FATALs boot
    # (NOT a silent clamp). The worker also re-clamps after re-hydrating from
    # Redis to defend against tampered/legacy job state. Bounded further by
    # max_audio_seconds at the pipeline boundary (final mp4 ≤ cap; padding is
    # trimmed if the TTS already hit the cap).
    idle_padding_sec: float = Field(default=0.4, ge=0.0, le=3.0)
    # SadTalker's OWN GFPGAN enhancer ("gfpgan"|"RestoreFormer"|""). Default OFF:
    # the existing R2 UPSCALE stage handles face restoration orthogonally, so we
    # avoid double-enhancing and don't need to bake SadTalker's gfpgan weights.
    sadtalker_enhancer: str = ""

    # --- R7-gaze (post-hoc microsaccade pass) -------------------------------
    # "off" = baseline (no post-process). "on" = run a mediapipe FaceMesh-driven
    # micro-iris-shift pass on the final mp4 frames: detect 478 landmarks per
    # frame (incl. 5 iris landmarks per eye via refine_landmarks), generate a
    # smoothed saccade target (random walk on a small disk, 1-pole IIR), warp
    # ONLY the iris disk per frame by (target - current) — keeps eyelids/sclera
    # untouched so the effect reads as gaze, not whole-eye drift.
    # Runs in an ISOLATED venv (mediapipe pins numpy<2 + a specific protobuf;
    # conflicts with the system stack would otherwise break worker imports).
    # Driven by scripts/gaze_infer.py — same subprocess pattern as XTTS/SadTalker.
    # Skips silently and logs a warning if the venv or its weights are missing
    # (keeps the un-gazed mp4 — never blocks a job on a polish stage).
    gaze_pass: str = "off"               # "off" | "on"
    gaze_infer_script: Path = Field(default=Path("/app/scripts/gaze_infer.py"))
    gaze_venv_python: Path = Field(default=Path("/opt/gaze-venv/bin/python"))
    # Max iris shift in pixels (clamped at the venv script). 2-4 px reads as a
    # natural saccade on a 256x256 face crop; higher reads as cross-eyed.
    gaze_max_shift_px: int = 3

    # --- TTS engine (R3) ----------------------------------------------------
    # "silero" = baseline: small/fast, permissive licence, ru+en, CPU or GPU.
    # "xtts"   = Coqui XTTS v2: livelier prosody + optional voice cloning. Runs
    #            in an ISOLATED venv (its newer transformers must not clobber the
    #            MuseTalk-validated pins) via subprocess. Licence is non-commercial
    #            (Coqui Public Model Licence) — fine for this demo, flag for prod.
    tts_engine: str = "silero"        # "silero" (default/fallback) | "xtts"

    # --- TTS (Silero) -------------------------------------------------------
    tts_language: str = "ru"          # default language pack
    tts_speaker: str = "aidar"        # default speaker for ru
    # 24000 is accepted by BOTH v4_ru and v3_en (48000 is rejected by some en
    # builds); downstream Whisper resamples to 16k anyway, so no quality loss.
    # XTTS is also native 24000, so the rate is shared across engines.
    tts_sample_rate: int = 24000
    # Baked local clone of snakers4/silero-models for offline-deterministic load.
    silero_repo_dir: Path = Field(default=Path("/opt/silero-models"))

    # --- TTS (XTTS v2) ------------------------------------------------------
    # The XTTS checkpoint (~1.8 GB) is fetched into a volume at runtime, gated on
    # TTS_ENGINE=xtts (see scripts/download_xtts.sh). Inference runs in a separate
    # venv interpreter (coqui-tts deps isolated from the worker's MuseTalk stack),
    # driven by scripts/xtts_infer.py — same subprocess pattern as MuseTalk.
    xtts_model_dir: Path = Field(default=Path("/opt/xtts/model"))
    xtts_venv_python: Path = Field(default=Path("/opt/xtts-venv/bin/python"))
    xtts_infer_script: Path = Field(default=Path("/app/scripts/xtts_infer.py"))
    xtts_temperature: float = 0.7     # XTTS sampling temperature (prosody variety)
    # Voice cloning: an uploaded reference clip is conditioned on by XTTS. Bound
    # its length so a too-short clip gives poor latents and a too-long one wastes
    # time / invites abuse (validated at upload via ffprobe).
    voice_clone_min_seconds: float = 3.0
    voice_clone_max_seconds: float = 30.0

    # --- Default avatar -----------------------------------------------------
    default_avatar: str = "default.png"

    # --- Avatar animation (R1) ----------------------------------------------
    # "image"  = baseline: a still portrait, frozen head (MuseTalk moves only
    #            the mouth). "video" = first animate a still portrait into a
    #            short idle loop (subtle head sway + blink) via LivePortrait,
    #            then lip-sync onto the moving head -> "talking person".
    # Avatars that are already videos are used as-is in BOTH modes.
    avatar_mode: str = "image"
    liveportrait_repo_dir: Path = Field(default=Path("/opt/LivePortrait"))
    # Neutral driving clip that imparts subtle idle motion onto the portrait;
    # baked into the image. Overridable so a tamer/different driver can be tried.
    idle_driving_template: Path = Field(
        default=Path("/opt/LivePortrait/assets/examples/driving/d0.mp4")
    )
    # Dampen the driver so motion stays subtle/idle (1.0 = full driver motion).
    idle_driving_multiplier: float = 0.6
    # NOTE: we deliberately do NOT pass LivePortrait's --flag_force_cpu. That flag
    # forces the WHOLE pipeline (incl. the heavy warping/generator torch models)
    # onto the CPU — minutes per clip. We keep torch on the GPU; its tiny
    # face-detect/landmark ONNX falls back to the CPU EP on its own (onnxruntime-
    # gpu <=1.24 ships no sm_120 kernels), exactly as MuseTalk's DWPose does here.

    # --- Face restoration / upscale (R2) ------------------------------------
    # "off" = baseline (no post-process). "gfpgan" = run GFPGAN over each output
    # frame's face after lip-sync to undo MuseTalk's (and LivePortrait's) mid-res
    # softening. Orthogonal to avatar_mode: it sharpens whatever the engine wrote.
    upscale: str = "off"
    # GFPGANv1.4 restorer weight; fetched into a volume at runtime only when
    # upscale != "off" (see scripts/download_gfpgan.sh). The smaller facexlib
    # detect/parse weights are baked into the image.
    gfpgan_model_path: Path = Field(default=Path("/opt/gfpgan/weights/GFPGANv1.4.pth"))
    # Frame-level blend of the restored frame over the original (1.0 = full
    # restoration; lower tempers over-smoothing / identity drift). Background is
    # untouched by GFPGAN, so this alpha effectively only dials the face region.
    # Clamped to (0, 1] at load; <= 0 / NaN disables restoration (keeps baseline).
    upscale_strength: float = 1.0

    # --- Validation / limits ------------------------------------------------
    min_text_length: int = 1
    max_text_length: int = 600        # ~ keeps video short
    max_audio_seconds: float = 60.0   # hard cap on synthesized audio length

    # --- R5: realism preset --------------------------------------------------
    # Bundle flag (balanced|max|''). Resolved at module load by
    # _apply_realism_preset(), which sets the four engine env vars to their
    # preset values for any keys still unset. Individual env vars still win.
    # INFORMATIONAL ONLY — DO NOT BRANCH ON THIS in pipeline code: the four
    # engine fields are the authoritative resolved state. Reading this in a
    # runtime path is a bug (the resolution has already happened upstream).
    realism_preset: str = ""

    # --- Caching / dedup ----------------------------------------------------
    # How long a finished job (and its dedup mapping) is retained, in seconds.
    result_ttl_seconds: int = 24 * 3600

    # --- Properties ---------------------------------------------------------
    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def video_dir(self) -> Path:
        return self.data_dir / "video"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def idle_dir(self) -> Path:
        # Cached idle driving loops generated from still portraits (R1).
        return self.data_dir / "idle"

    @property
    def voice_samples_dir(self) -> Path:
        # Uploaded reference clips for XTTS voice cloning (R3).
        return self.data_dir / "voice_samples"

    @property
    def avatars_dir(self) -> Path:
        return self.assets_dir / "avatars"

    def ensure_dirs(self) -> None:
        for d in (
            self.audio_dir, self.video_dir, self.upload_dir,
            self.avatars_dir, self.idle_dir, self.voice_samples_dir,
            # F1 LLM-Arena X2: F1's preview / poster cache directories must
            # exist before the first request to avoid a FileNotFoundError on
            # cache write. /health surfaces their presence (PR-X1).
            self.data_dir / "previews", self.data_dir / "posters",
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
