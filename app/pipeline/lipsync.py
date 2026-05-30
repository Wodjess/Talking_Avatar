"""Pluggable lip-sync engine interface.

The pipeline depends only on the ``LipSyncEngine`` contract, so the concrete
model (MuseTalk today, Wav2Lip/SadTalker tomorrow) can be swapped via the
``LIPSYNC_ENGINE`` setting without touching the API or orchestration code.
"""
from __future__ import annotations

import abc
import subprocess
import threading
from pathlib import Path

from ..config import settings
from ..logging_conf import get_logger

log = get_logger(__name__)


class LipSyncEngine(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def warmup(self) -> None:
        """Load weights into memory/VRAM. Safe to call repeatedly."""

    @abc.abstractmethod
    def generate(
        self,
        *,
        avatar_path: Path,
        audio_path: Path,
        out_path: Path,
        fps: int,
        job_id: str | None = None,
        expression_scale: float | None = None,
        still_mode: bool | None = None,
        preprocess: str | None = None,
    ) -> None:
        """Render ``out_path`` (mp4 with audio) lip-syncing the avatar to the audio.

        ``expression_scale`` / ``still_mode`` / ``preprocess`` are F6 per-job
        overrides — None means "use the engine's settings default".
        MuseTalk + Dummy ignore them.
        """


class DummyEngine(LipSyncEngine):
    """No-ML fallback that muxes a static image with the audio.

    NOT real lip-sync (the ТЗ explicitly excludes slideshows) — it exists only
    to exercise the full API/queue/storage flow on machines without a GPU.
    """

    name = "dummy"

    def warmup(self) -> None:
        log.warning("DummyEngine active — output is a static slideshow, NOT lip-sync")

    def generate(
        self, *, avatar_path, audio_path, out_path, fps, job_id=None,
        expression_scale=None, still_mode=None, preprocess=None,
    ):
        jlog = get_logger(__name__, job_id)
        jlog.warning("dummy lipsync: producing static-image video (testing only)")
        cmd = [
            "ffmpeg", "-y", "-loop", "1", "-i", str(avatar_path),
            "-i", str(audio_path), "-c:v", "libx264", "-tune", "stillimage",
            "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p",
            "-vf", f"scale=trunc(iw/2)*2:trunc(ih/2)*2,fps={fps}",
            "-shortest", str(out_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)


_engines: dict[str, LipSyncEngine] = {}
_lock = threading.Lock()


def get_engine(kind: str | None = None) -> LipSyncEngine:
    """Return the configured lip-sync engine as a warmed, per-kind singleton.

    ``kind`` defaults to ``settings.lipsync_engine``; the pipeline passes the
    value persisted on the job so the worker renders each job under the engine it
    was hashed/dedup'd as (not whatever the live setting happens to be after a
    LIPSYNC_ENGINE flip / across staggered API+worker restarts) — mirroring
    ``tts.get_engine`` and how avatar_mode/upscale are read back per-job.
    """
    kind = (kind or settings.lipsync_engine or "musetalk").lower()
    with _lock:
        eng = _engines.get(kind)
        if eng is None:
            if kind == "musetalk":
                from .musetalk_engine import MuseTalkEngine

                eng = MuseTalkEngine()
            elif kind == "sadtalker":
                from .sadtalker_engine import SadTalkerEngine

                eng = SadTalkerEngine()
            elif kind == "dummy":
                eng = DummyEngine()
            else:
                raise ValueError(f"unknown LIPSYNC_ENGINE: {kind}")
            log.info("lipsync engine = %s", eng.name)
            eng.warmup()
            _engines[kind] = eng
        return eng
