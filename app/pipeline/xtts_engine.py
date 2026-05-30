"""Coqui XTTS v2 TTS engine — expressive prosody + optional voice cloning.

XTTS runs in an ISOLATED virtualenv (``settings.xtts_venv_python``) driven via
subprocess, exactly like MuseTalk. The reason is dependency isolation: coqui-tts
pulls a newer ``transformers`` (and friends) than the MuseTalk-validated pins the
worker's main interpreter holds. The venv is built ``--system-site-packages`` so
it SHARES the cu128 torch/torchaudio (no second multi-GB torch) while its unique
deps shadow the system copies for the venv interpreter only — the worker process
itself never imports coqui-tts, so the proven MuseTalk stack is untouched.

A fresh subprocess per call also bounds VRAM: XTTS (~1.8 GB) is loaded, used and
freed each job rather than sitting resident alongside other workloads sharing the
shared GPU. The cost is a cold model load per clip (~seconds) — acceptable next
to MuseTalk's per-job reload; a warm server is a future optimisation.
"""
from __future__ import annotations

import os
import subprocess
import wave
from pathlib import Path
from typing import Optional

from ..config import settings
from ..logging_conf import get_logger
from .tts import TTSEngine

log = get_logger(__name__)


def _parse_duration(stdout: str) -> Optional[float]:
    for line in reversed(stdout.splitlines()):
        if line.startswith("DURATION="):
            try:
                return float(line.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _wav_seconds(path: Path) -> float:
    # Stdlib fallback when the subprocess didn't print DURATION (e.g. resampled
    # output) — no torchaudio/soundfile needed in the worker's main interpreter.
    with wave.open(str(path), "rb") as w:
        frames = w.getnframes()
        rate = w.getframerate() or 1
        return frames / rate


class XTTSEngine(TTSEngine):
    name = "xtts"
    supports_cloning = True

    def warmup(self) -> None:
        # Light prerequisite checks only — the model loads inside the venv
        # subprocess per call, so we don't import/allocate anything heavy here.
        py = Path(settings.xtts_venv_python)
        model = Path(settings.xtts_model_dir)
        if not py.exists():
            log.warning("xtts: venv python missing at %s (image build issue?)", py)
        if not model.exists():
            log.warning(
                "xtts: model dir missing at %s — the worker entrypoint fetches it "
                "when TTS_ENGINE=xtts; jobs will fail until present", model,
            )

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
        jlog = get_logger(__name__, job_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(settings.xtts_venv_python), str(settings.xtts_infer_script),
            "--text", text,
            "--language", language,
            "--out", str(out_path),
            "--model-dir", str(settings.xtts_model_dir),
            "--sample-rate", str(settings.tts_sample_rate),
            "--max-seconds", str(settings.max_audio_seconds),
            "--temperature", str(settings.xtts_temperature),
            "--device", settings.device,
        ]
        if speaker_wav is not None:
            cmd += ["--speaker-wav", str(speaker_wav)]
        else:
            cmd += ["--speaker", voice]

        # Force offline + acknowledge the (non-commercial) model licence so the
        # subprocess never reaches the network mid-job.
        env = {
            **os.environ,
            "COQUI_TOS_AGREED": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
        }

        jlog.info(
            "tts(xtts): synthesizing %d chars, voice=%s clone=%s",
            len(text), voice, speaker_wav is not None,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            # Surface the tail of the subprocess stderr on the job so failures are
            # diagnosable (not just "no output").
            tail = (proc.stderr or "").strip()[-800:]
            raise RuntimeError(f"xtts synthesis failed (rc={proc.returncode}): {tail}")

        if not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError("xtts produced no audio output")

        duration = _parse_duration(proc.stdout)
        if duration is None:
            try:
                duration = _wav_seconds(out_path)
            except Exception:  # noqa: BLE001 — duration is best-effort metadata
                duration = 0.0
        jlog.info("tts(xtts): wrote %s (%.2fs)", out_path.name, duration)
        return duration
