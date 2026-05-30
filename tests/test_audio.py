"""R6.c+d: silence padding so SadTalker produces idle frames at clip ends.

Two contracts:
1. `pad_with_silence` adds the requested lead/tail silence (drives ffmpeg) and
   no-ops at 0/0 as a copy.
2. `run_pipeline` only pads when LIPSYNC_ENGINE is the persisted-on-job
   sadtalker (silence under MuseTalk would freeze the mouth — visually broken).
"""
from __future__ import annotations

import struct
import subprocess
import wave
from pathlib import Path

import pytest

from app.pipeline.audio import pad_with_silence


# ---- unit: pad_with_silence ------------------------------------------------

def _write_tone_wav(path: Path, seconds: float = 0.4, rate: int = 24000) -> None:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        # Non-zero samples so we can tell silence from signal if needed.
        for _ in range(n):
            f.writeframes(struct.pack("<h", 1000))


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        return f.getnframes() / f.getframerate()


def _ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True, timeout=5)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False
    return True


# Skip ONLY the helpers that shell out to ffmpeg — pipeline-integration tests
# below mock pad_with_silence and don't need it locally.
needs_ffmpeg = pytest.mark.skipif(
    not _ffmpeg_available(),
    reason="ffmpeg not installed in this environment (only runs in the worker image)",
)


@needs_ffmpeg
def test_pad_with_silence_lead_and_tail(tmp_path):
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    _write_tone_wav(src, seconds=0.4)

    pad_with_silence(src, dst, lead_sec=0.2, tail_sec=0.3)

    out_dur = _wav_duration(dst)
    # Float-rounding wobble across ffmpeg filter graphs is small; 50 ms slack.
    assert out_dur == pytest.approx(0.4 + 0.2 + 0.3, abs=0.05)


def test_pad_with_silence_zero_zero_is_copy(tmp_path):
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    _write_tone_wav(src, seconds=0.3)

    pad_with_silence(src, dst, lead_sec=0.0, tail_sec=0.0)

    # No ffmpeg work — file copied byte-for-byte (our wav is deterministic).
    assert dst.exists()
    assert dst.read_bytes() == src.read_bytes()


@needs_ffmpeg
def test_pad_with_silence_only_tail(tmp_path):
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    _write_tone_wav(src, seconds=0.3)

    pad_with_silence(src, dst, lead_sec=0.0, tail_sec=0.4)

    assert _wav_duration(dst) == pytest.approx(0.3 + 0.4, abs=0.05)


@needs_ffmpeg
def test_pad_with_silence_only_lead(tmp_path):
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    _write_tone_wav(src, seconds=0.3)

    pad_with_silence(src, dst, lead_sec=0.4, tail_sec=0.0)

    assert _wav_duration(dst) == pytest.approx(0.3 + 0.4, abs=0.05)


def test_pad_with_silence_negative_rejected(tmp_path):
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    _write_tone_wav(src)
    with pytest.raises(ValueError, match="non-negative"):
        pad_with_silence(src, dst, lead_sec=-0.1, tail_sec=0.0)


# ---- integration: pipeline gates on persisted lipsync_engine ----------------

def _wire_pipeline(monkeypatch, tmp_path, job, *, padded: list, lipsync_audio: list,
                   updates: dict | None = None):
    from app import jobs as job_module
    from app.config import settings
    from app.pipeline import pipeline as pl
    from app.pipeline import upscale as upscale_module

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(job_module, "get_job", lambda jid: job)
    # Capture update_job calls so tests can assert the final duration_sec etc.
    captured_updates = updates if updates is not None else {}
    def _capture_update(jid, **kw):
        captured_updates.update(kw)
    monkeypatch.setattr(job_module, "update_job", _capture_update)
    monkeypatch.setattr(pl, "resolve_avatar", lambda aid: tmp_path / "av.png")
    monkeypatch.setattr(pl, "resolve_voice_sample", lambda sid: None)
    monkeypatch.setattr(pl, "resolve_driving_avatar", lambda p, **kw: p)

    class FakeTTS:
        def synthesize(self, **kw):
            kw["out_path"].parent.mkdir(parents=True, exist_ok=True)
            kw["out_path"].write_bytes(b"wav")
            return 1.0

    monkeypatch.setattr(pl.tts, "get_engine", lambda kind=None: FakeTTS())

    def fake_pad(in_path, out_path, *, lead_sec, tail_sec):
        padded.append({"lead": lead_sec, "tail": tail_sec, "out": out_path})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"padded")

    # The pipeline imports audio lazily — patch the module attribute used at
    # call site so we don't depend on the import order.
    from app.pipeline import audio as audio_module
    monkeypatch.setattr(audio_module, "pad_with_silence", fake_pad)

    class FakeLip:
        def generate(self, **kw):
            lipsync_audio.append(Path(kw["audio_path"]).name)
            kw["out_path"].parent.mkdir(parents=True, exist_ok=True)
            kw["out_path"].write_bytes(b"mp4")

    monkeypatch.setattr(pl, "get_engine", lambda kind=None: FakeLip())
    monkeypatch.setattr(upscale_module, "maybe_restore", lambda **kw: True)
    return pl


def _base_job(**overrides) -> dict:
    job = {
        "job_id": "jx", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "image",
        "upscale": "off", "tts_engine": "silero", "voice_sample": "",
        "lipsync_engine": "sadtalker",
        "idle_padding_sec": "0.4",
        "req_hash": "h",
    }
    job.update(overrides)
    return job


def test_pipeline_pads_audio_for_sadtalker(monkeypatch, tmp_path):
    padded, lipsync_audio, updates = [], [], {}
    pl = _wire_pipeline(
        monkeypatch, tmp_path, _base_job(),
        padded=padded, lipsync_audio=lipsync_audio, updates=updates,
    )
    pl.run_pipeline("jx")

    assert len(padded) == 1
    assert padded[0]["lead"] == pytest.approx(0.4)
    assert padded[0]["tail"] == pytest.approx(0.4)
    # The lip-sync engine MUST see the padded audio, not the original.
    assert lipsync_audio == [padded[0]["out"].name]
    # E3: the final duration_sec persisted on the job must reflect the
    # PADDED length (raw TTS 1.0s + 2·0.4s padding = 1.8s). If a refactor drops
    # the `duration += 2 * idle_padding` line the JobStatusResponse contract
    # documented in U1 silently regresses.
    assert updates.get("status") == "done"
    assert updates.get("duration_sec") == pytest.approx(1.0 + 2 * 0.4, abs=0.01)


def test_pipeline_does_not_pad_for_musetalk(monkeypatch, tmp_path):
    padded, lipsync_audio = [], []
    pl = _wire_pipeline(
        monkeypatch, tmp_path,
        _base_job(lipsync_engine="musetalk"),
        padded=padded, lipsync_audio=lipsync_audio,
    )
    pl.run_pipeline("jx")

    # MuseTalk would freeze the mouth on silence -> we must NOT pad.
    assert padded == []
    # Lip-sync still ran, on the unpadded TTS output.
    assert lipsync_audio and not lipsync_audio[0].endswith("_padded.wav")


def test_pipeline_does_not_pad_when_disabled(monkeypatch, tmp_path):
    # idle_padding_sec=0 is the off switch even under SadTalker.
    padded, lipsync_audio = [], []
    pl = _wire_pipeline(
        monkeypatch, tmp_path,
        _base_job(idle_padding_sec="0"),
        padded=padded, lipsync_audio=lipsync_audio,
    )
    pl.run_pipeline("jx")

    assert padded == []


def test_pipeline_no_padding_field_treated_as_zero(monkeypatch, tmp_path):
    # A pre-R6 job has no idle_padding_sec field. It was hashed without one and
    # must not be retroactively padded by a worker on the new code path.
    job = _base_job()
    job.pop("idle_padding_sec")
    padded, lipsync_audio = [], []
    pl = _wire_pipeline(monkeypatch, tmp_path, job, padded=padded, lipsync_audio=lipsync_audio)
    pl.run_pipeline("jx")

    assert padded == []
