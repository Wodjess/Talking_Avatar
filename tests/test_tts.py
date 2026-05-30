"""R3 TTS-engine tests (no GPU / no torch / no coqui-tts install needed).

These exercise the engine abstraction + factory and the XTTS subprocess driver's
command construction (the model itself runs in an isolated venv we don't invoke
here). The Silero engine imports torch at module level, so its one factory test
is guarded by importorskip — everything else is dependency-free.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.pipeline import tts, xtts_engine
from app.pipeline.xtts_engine import XTTSEngine


@pytest.fixture(autouse=True)
def _reset_engines():
    # Engines are cached per-kind process-wide; clear between tests so a
    # monkeypatched setting can't leak a warmed singleton across cases.
    tts._engines.clear()
    yield
    tts._engines.clear()


def test_unknown_engine_raises():
    with pytest.raises(ValueError):
        tts.get_engine("nope")


def test_factory_returns_xtts():
    eng = tts.get_engine("xtts")
    assert eng.name == "xtts" and eng.supports_cloning is True
    # cached per kind
    assert tts.get_engine("xtts") is eng


def test_factory_silero(monkeypatch):
    pytest.importorskip("torch")
    from app.pipeline import silero_engine

    # Don't actually load weights (no /opt/silero-models on the test host).
    monkeypatch.setattr(silero_engine.SileroEngine, "warmup", lambda self: None)
    eng = tts.get_engine("silero")
    assert eng.name == "silero" and eng.supports_cloning is False


def test_parse_duration():
    assert xtts_engine._parse_duration("foo\nDURATION=1.2345\n") == pytest.approx(1.2345)
    assert xtts_engine._parse_duration("no marker here") is None


def test_wav_seconds_reads_real_wav(tmp_path):
    import wave

    p = tmp_path / "tone.wav"
    sr, n = 16000, 8000  # 0.5 s
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * n)
    assert xtts_engine._wav_seconds(p) == pytest.approx(0.5)


def test_xtts_duration_falls_back_to_wav(monkeypatch, tmp_path):
    # If the subprocess prints no DURATION line, the engine falls back to reading
    # the wav header (stdlib) rather than returning a wrong/zero duration.
    import wave

    out = tmp_path / "e.wav"

    def fake_run(cmd, capture_output, text, env):
        target = cmd[cmd.index("--out") + 1]
        with wave.open(target, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 24000)  # 1.0 s
        return SimpleNamespace(returncode=0, stdout="(no duration line)\n", stderr="")

    monkeypatch.setattr(xtts_engine.subprocess, "run", fake_run)
    dur = XTTSEngine().synthesize(
        text="x", language="en", voice="Claribel Dervla", out_path=out
    )
    assert dur == pytest.approx(1.0)


def _fake_run_factory(captured, *, rc=0, stdout="DURATION=1.5\n", stderr="", write=True):
    def fake_run(cmd, capture_output, text, env):
        captured["cmd"] = cmd
        captured["env"] = env
        if write:
            out = cmd[cmd.index("--out") + 1]
            Path(out).write_bytes(b"RIFFfakewav")
        return SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)

    return fake_run


def test_xtts_builds_builtin_speaker_command(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(xtts_engine.subprocess, "run", _fake_run_factory(captured))

    out = tmp_path / "a.wav"
    dur = XTTSEngine().synthesize(
        text="hello", language="en", voice="Claribel Dervla", out_path=out
    )
    assert dur == pytest.approx(1.5)
    cmd = captured["cmd"]
    assert "--speaker" in cmd and cmd[cmd.index("--speaker") + 1] == "Claribel Dervla"
    assert "--speaker-wav" not in cmd
    # offline + licence-acknowledged env is forced for the subprocess.
    assert captured["env"]["COQUI_TOS_AGREED"] == "1"
    assert captured["env"]["TRANSFORMERS_OFFLINE"] == "1"


def test_xtts_builds_clone_command(monkeypatch, tmp_path):
    # When a reference clip is given, cloning takes precedence: --speaker-wav is
    # passed and the built-in --speaker is omitted entirely.
    captured = {}
    monkeypatch.setattr(xtts_engine.subprocess, "run", _fake_run_factory(captured))

    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"fake")
    out = tmp_path / "b.wav"
    XTTSEngine().synthesize(
        text="hi", language="ru", voice="ignored", out_path=out, speaker_wav=ref
    )
    cmd = captured["cmd"]
    assert "--speaker-wav" in cmd and cmd[cmd.index("--speaker-wav") + 1] == str(ref)
    assert "--speaker" not in cmd


def test_xtts_nonzero_exit_raises(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(
        xtts_engine.subprocess, "run",
        _fake_run_factory(captured, rc=3, stderr="unknown speaker", write=False),
    )
    with pytest.raises(RuntimeError, match="xtts synthesis failed"):
        XTTSEngine().synthesize(
            text="x", language="en", voice="Nobody", out_path=tmp_path / "c.wav"
        )


def test_xtts_missing_output_raises(monkeypatch, tmp_path):
    # rc==0 but the script wrote nothing -> treat as failure (graceful contract).
    captured = {}
    monkeypatch.setattr(
        xtts_engine.subprocess, "run",
        _fake_run_factory(captured, write=False),
    )
    with pytest.raises(RuntimeError, match="no audio output"):
        XTTSEngine().synthesize(
            text="x", language="en", voice="Claribel Dervla", out_path=tmp_path / "d.wav"
        )
