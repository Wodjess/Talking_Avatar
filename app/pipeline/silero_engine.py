"""Silero TTS engine (the default / fallback).

Silero is the MVP choice: small, fast, permissive licence, solid Russian +
English quality, several ready-made voices, runs on CPU or GPU. Models are
loaded once per language and cached for the worker's lifetime. No cloning.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import torch

from ..catalog import SILERO_PACKAGE
from ..config import settings
from ..logging_conf import get_logger
from .tts import TTSEngine

log = get_logger(__name__)


def _resolve_device() -> torch.device:
    if settings.device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class SileroEngine(TTSEngine):
    name = "silero"
    supports_cloning = False

    def __init__(self) -> None:
        self._models: dict[str, torch.nn.Module] = {}
        self._lock = threading.Lock()

    def warmup(self) -> None:
        # Preload the default-language model so a load failure surfaces at worker
        # start, not on the first job. Other languages load lazily on demand.
        self._get_model(settings.tts_language)

    def _get_model(self, language: str) -> torch.nn.Module:
        pkg = SILERO_PACKAGE.get(language)
        if pkg is None:
            raise ValueError(f"unsupported TTS language: {language}")

        with self._lock:
            if language not in self._models:
                log.info("loading Silero TTS model package=%s", pkg)
                # Prefer the baked local repo (no GitHub round-trip at runtime);
                # fall back to the hub spec when running outside the image.
                local_repo = Path(settings.silero_repo_dir)
                if local_repo.exists():
                    model, _ = torch.hub.load(
                        repo_or_dir=str(local_repo), source="local",
                        model="silero_tts", language=language, speaker=pkg,
                        trust_repo=True,
                    )
                else:
                    model, _ = torch.hub.load(
                        repo_or_dir="snakers4/silero-models",
                        model="silero_tts", language=language, speaker=pkg,
                        trust_repo=True,
                    )
                model.to(_resolve_device())
                self._models[language] = model
            return self._models[language]

    def synthesize(
        self,
        *,
        text: str,
        language: str,
        voice: str,
        out_path: Path,
        speaker_wav: Optional[Path] = None,  # ignored: Silero has no cloning
        job_id: Optional[str] = None,
    ) -> float:
        jlog = get_logger(__name__, job_id)
        model = self._get_model(language)
        sr = settings.tts_sample_rate

        jlog.info("tts(silero): synthesizing %d chars, voice=%s", len(text), voice)
        # put_accent / put_yo are Russian-only options; the English model rejects them.
        extra = {"put_accent": True, "put_yo": True} if language == "ru" else {}
        audio = model.apply_tts(text=text, speaker=voice, sample_rate=sr, **extra)
        audio = audio.squeeze()  # normalize to 1-D so trim axis == length axis

        # Enforce the max-duration limit (bounds final video length).
        max_samples = int(settings.max_audio_seconds * sr)
        if audio.shape[-1] > max_samples:
            jlog.warning(
                "tts: audio %.1fs exceeds cap %.1fs — trimming",
                audio.shape[-1] / sr,
                settings.max_audio_seconds,
            )
            audio = audio[:max_samples]

        out_path.parent.mkdir(parents=True, exist_ok=True)
        import torchaudio

        torchaudio.save(str(out_path), audio.unsqueeze(0).cpu(), sample_rate=sr)
        duration = audio.shape[-1] / sr
        jlog.info("tts(silero): wrote %s (%.2fs)", out_path.name, duration)
        return duration
