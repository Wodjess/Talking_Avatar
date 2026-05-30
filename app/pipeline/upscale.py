"""Face restoration / upscale post-process (R2).

After the lip-sync engine writes its mp4, GFPGAN re-synthesizes the face region
of every frame to undo the mid-resolution softening MuseTalk (and, in video
mode, LivePortrait's warp/generator) introduce. The pipeline calls
``maybe_restore`` which is a graceful no-op when ``UPSCALE=off`` or when the
restorer can't load — a round must never break the proven baseline output.

Design notes:
- GFPGAN/basicsr are imported lazily (inside the restorer) so this module — and
  the unit tests — import fine on a machine without those heavy deps.
- ``basicsr`` does ``from torchvision.transforms.functional_tensor import ...``,
  a module removed in torchvision >= 0.17 (we run 0.22). We alias it to
  ``torchvision.transforms.functional`` (which still exposes ``rgb_to_grayscale``)
  via ``sys.modules`` BEFORE importing gfpgan — same intent as the MuseTalk
  ``patches/`` overlay, but no source edit needed.
- Restoration runs at upscale=1 (dims unchanged → output stays even for libx264)
  and feeds raw frames straight into a single ffmpeg encode whose audio track is
  one AAC encode of the TTS wav (the wav is PCM, so ``-c:a copy`` is not possible;
  we reuse the canonical TTS source rather than transcoding the muxed track).
- VRAM: unlike MuseTalk (a subprocess that frees its VRAM on exit), GFPGAN runs
  IN-PROCESS and the restorer is a warm singleton, so its model weights
  (GFPGANv1.4 + RetinaFace + ParseNet, a few hundred MB) stay resident for the
  worker's lifetime. We free the per-frame caching-allocator slack after every
  attempt and bound growth via PYTORCH_CUDA_ALLOC_CONF (set in the entrypoint) so
  the shared GPU isn't starved alongside neighboring workloads.
"""
from __future__ import annotations

import math
import subprocess
import sys
import threading
from pathlib import Path

from ..config import settings
from ..logging_conf import get_logger

log = get_logger(__name__)


def _install_torchvision_shim() -> None:
    """Make ``torchvision.transforms.functional_tensor`` resolvable for basicsr."""
    name = "torchvision.transforms.functional_tensor"
    if name in sys.modules:
        return
    import torchvision.transforms.functional as F  # noqa: N812

    sys.modules[name] = F


def _release_vram() -> None:
    """Return reserved-but-free CUDA blocks to the shared device. Self-guarded:
    this is best-effort cleanup and must never break the graceful-fallback path
    (torch may be absent here, or the CUDA context never initialized)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - cleanup must not propagate
        pass


class FaceRestorer:
    """Restore faces in a finished video in place (audio re-muxed from wav)."""

    name = "base"

    def available(self) -> bool:  # pragma: no cover - overridden
        return False

    def restore_video(self, *, in_video: Path, audio_path: Path, out_video: Path, job_id=None) -> None:  # pragma: no cover
        raise NotImplementedError


class GFPGANRestorer(FaceRestorer):
    name = "gfpgan"

    def __init__(self) -> None:
        self.model_path = Path(settings.gfpgan_model_path)
        # Clamp to (0, 1]; NaN/inf/<=0 means "no restoration" (available() False).
        s = float(settings.upscale_strength)
        self.strength = 0.0 if (not math.isfinite(s) or s <= 0.0) else min(1.0, s)
        self._restorer = None  # lazy GFPGANer (loaded once, reused)

    def available(self) -> bool:
        if self.strength <= 0.0:
            log.info("GFPGAN: upscale_strength <= 0 — restoration disabled, keeping baseline")
            return False
        if not self.model_path.exists():
            log.warning("GFPGAN: weight missing at %s", self.model_path)
            return False
        try:
            self._load()
        except Exception:  # noqa: BLE001 - any import/load failure -> unavailable
            log.exception("GFPGAN: failed to load restorer")
            return False
        return True

    def _load(self):
        if self._restorer is not None:
            return self._restorer
        _install_torchvision_shim()
        import torch
        from gfpgan import GFPGANer

        device = torch.device("cuda" if settings.device == "cuda" and torch.cuda.is_available() else "cpu")
        # arch/channel_multiplier are GFPGANv1.4's; bg_upsampler=None keeps the
        # background as-is (no RealESRGAN dep) and upscale=1 preserves dims.
        self._restorer = GFPGANer(
            model_path=str(self.model_path),
            upscale=1,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
            device=device,
        )
        log.info("GFPGAN restorer loaded (device=%s, strength=%.2f)", device, self.strength)
        return self._restorer

    def _restore_frame(self, frame, restorer):
        # GFPGANer's inference entrypoint is enhance() (there is NO .restore()).
        # only_center_face: our avatars are single-subject; restoring only the
        # central face avoids touching incidental background faces. No face ->
        # enhance returns the input frame unchanged.
        _, _, restored = restorer.enhance(
            frame, has_aligned=False, only_center_face=True, paste_back=True
        )
        if restored is None:
            return frame
        if restored.shape[:2] != frame.shape[:2]:
            import cv2

            restored = cv2.resize(restored, (frame.shape[1], frame.shape[0]))
        if self.strength >= 1.0:
            return restored
        # Blend restored over original (bg is identical, so this dials the face).
        import cv2

        return cv2.addWeighted(restored, self.strength, frame, 1.0 - self.strength, 0.0)

    def restore_video(self, *, in_video: Path, audio_path: Path, out_video: Path, job_id=None) -> None:
        import tempfile
        import time

        import cv2
        import numpy as np

        jlog = get_logger(__name__, job_id)
        restorer = self._load()

        cap = cv2.VideoCapture(str(in_video))
        if not cap.isOpened():
            raise RuntimeError(f"GFPGAN: cannot open {in_video}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or math.isnan(fps):
            fps = float(settings.video_fps)
        if w <= 0 or h <= 0:
            cap.release()
            raise RuntimeError(f"GFPGAN: bad frame size {w}x{h} for {in_video}")

        # Encode restored raw frames straight to a temp file, re-muxing the TTS
        # wav (same audio MuseTalk muxed; single PCM->AAC encode, no stream-copy).
        tmp_out = out_video.with_suffix(".gfpgan.tmp.mp4")
        tmp_out.unlink(missing_ok=True)  # clear any orphan from a prior hard-kill
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostats",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-i", str(audio_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", str(tmp_out),
        ]
        n = 0
        t0 = time.monotonic()
        try:
            # stderr -> a real file, NOT a PIPE: we only drain it after the write
            # loop, and a PIPE could fill its buffer mid-stream and deadlock
            # (ffmpeg blocks writing stderr -> stops reading stdin -> we block).
            with tempfile.TemporaryFile() as errf:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errf)
                jlog.info("gfpgan: restoring %s (%dx%d @ %.2ffps)", in_video.name, w, h, fps)
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        out = self._restore_frame(frame, restorer)
                        proc.stdin.write(np.ascontiguousarray(out, dtype=np.uint8).tobytes())
                        n += 1
                except BrokenPipeError:
                    pass  # ffmpeg died early; rc/stderr below carry the real reason
                finally:
                    cap.release()
                    if proc.stdin:
                        proc.stdin.close()
                    rc = proc.wait()
                errf.seek(0)
                err = errf.read().decode("utf-8", "replace")

            if n == 0:
                raise RuntimeError(f"GFPGAN: decoded no frames from {in_video}")
            if rc != 0 or not tmp_out.exists() or tmp_out.stat().st_size == 0:
                raise RuntimeError(f"GFPGAN: ffmpeg failed (rc={rc})\n--- log tail ---\n{err[-1500:]}")

            tmp_out.replace(out_video)
        except BaseException:
            # Any failure (incl. mid-frame CUDA OOM / worker shutdown): drop the
            # partial temp so it can't accumulate, and let the baseline survive.
            tmp_out.unlink(missing_ok=True)
            raise
        finally:
            _release_vram()  # return per-frame allocator slack to the shared GPU

        jlog.info("gfpgan: restored %d frames in %.1fs -> %s", n, time.monotonic() - t0, out_video.name)


_restorer: FaceRestorer | None = None
_lock = threading.Lock()


def _get_restorer(mode: str) -> FaceRestorer | None:
    """Return a warmed restorer for ``mode`` (process-wide singleton), or None."""
    global _restorer
    with _lock:
        if _restorer is None or _restorer.name != mode:
            if mode == "gfpgan":
                _restorer = GFPGANRestorer()
            else:
                log.warning("upscale: unknown UPSCALE=%s — skipping restoration", mode)
                return None
        return _restorer


def maybe_restore(*, video: Path, audio_path: Path, mode: str | None = None, job_id=None) -> bool:
    """Restore the face in ``video`` in place if upscaling is enabled.

    Returns True iff restoration actually ran to completion (or was not
    requested). Returns False when restoration was requested but did NOT happen
    (disabled/unavailable/error) — the caller uses this to avoid caching an
    un-restored clip under an ``upscale=gfpgan`` dedup key.

    Graceful by contract: any failure leaves the original ``video`` untouched so
    the round never regresses the baseline. Caller passes the mode persisted on
    the job; falls back to settings for jobs that predate the field.
    """
    jlog = get_logger(__name__, job_id)
    mode = (mode or settings.upscale or "off").lower()
    if mode == "off":
        return True  # nothing requested — "done" is honest for an off job
    try:
        restorer = _get_restorer(mode)
        if restorer is None or not restorer.available():
            jlog.warning("upscale: restorer '%s' unavailable — keeping original output", mode)
            return False
        restorer.restore_video(
            in_video=Path(video), audio_path=Path(audio_path), out_video=Path(video), job_id=job_id
        )
        return True
    except Exception:  # noqa: BLE001 - never let restoration break a finished job
        jlog.exception("upscale: restoration failed — keeping original output")
        _release_vram()
        return False
