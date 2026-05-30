"""Pluggable text-to-speech engine interface.

The pipeline depends only on the ``TTSEngine`` contract, so the concrete model
(Silero today, XTTS for expressive/cloned voice) is swappable via the
``TTS_ENGINE`` setting without touching the API or orchestration code — exactly
mirroring ``LipSyncEngine`` in ``lipsync.py``. Silero stays the default and the
fallback. Engines are warmed-up singletons, cached *per kind* so a worker that
processes jobs created under different ``TTS_ENGINE`` values (the dedup key keeps
them distinct) can serve each without re-warming.
"""
from __future__ import annotations

import abc
import threading
from pathlib import Path
from typing import Optional

from ..config import settings
from ..logging_conf import get_logger

log = get_logger(__name__)


class TTSEngine(abc.ABC):
    name: str = "base"
    # Whether the engine can clone a voice from a reference clip (speaker_wav).
    supports_cloning: bool = False

    @abc.abstractmethod
    def warmup(self) -> None:
        """Load weights / validate prerequisites. Safe to call repeatedly."""

    @abc.abstractmethod
    def synthesize(
        self,
        *,
        text: str,
        language: str,
        voice: str,
        out_path: Path,
        speaker_wav: Optional[Path] = None,
        job_id: Optional[str] = None,
    ) -> float:
        """Synthesize ``text`` to a wav at ``out_path``. Returns duration (s).

        ``speaker_wav`` is an optional reference clip for cloning; engines that
        don't support it (``supports_cloning`` is False) ignore it.
        """


_engines: dict[str, TTSEngine] = {}
_lock = threading.Lock()


def get_engine(kind: Optional[str] = None) -> TTSEngine:
    """Return the configured TTS engine as a warmed, per-kind singleton.

    ``kind`` defaults to ``settings.tts_engine``; the pipeline passes the value
    persisted on the job so the worker matches the API's dedup decision.
    """
    kind = (kind or settings.tts_engine or "silero").lower()
    with _lock:
        eng = _engines.get(kind)
        if eng is None:
            if kind == "silero":
                from .silero_engine import SileroEngine

                eng = SileroEngine()
            elif kind == "xtts":
                from .xtts_engine import XTTSEngine

                eng = XTTSEngine()
            else:
                raise ValueError(f"unknown TTS_ENGINE: {kind}")
            log.info("tts engine = %s (cloning=%s)", eng.name, eng.supports_cloning)
            eng.warmup()
            _engines[kind] = eng
        return eng
