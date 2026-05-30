"""Pipeline-wiring tests for R3 TTS-engine selection (no GPU / no torch).

Guards the glue that R3 added to run_pipeline: the TTS engine + clone reference
are taken from the JOB's persisted fields (not the worker's live settings) so the
worker matches the API's dedup decision. Everything heavy (engines, avatar
resolution, restore) is stubbed.
"""
import pytest

from app import jobs
from app.config import settings
from app.pipeline import pipeline as pl
from app.pipeline import upscale


def _wire(monkeypatch, tmp_path, job, *, calls, captured):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(jobs, "get_job", lambda jid: job)
    monkeypatch.setattr(jobs, "update_job", lambda jid, **kw: captured.setdefault("updates", {}).update(kw))
    monkeypatch.setattr(pl, "resolve_avatar", lambda aid: tmp_path / "av.png")
    monkeypatch.setattr(pl, "resolve_driving_avatar", lambda p, **kw: p)
    monkeypatch.setattr(
        pl, "resolve_voice_sample",
        lambda sid: (tmp_path / sid) if sid else None,
    )

    class FakeTTS:
        def synthesize(self, **kw):
            calls.update(kw)
            kw["out_path"].parent.mkdir(parents=True, exist_ok=True)
            kw["out_path"].write_bytes(b"wav")
            return 1.0

    def fake_get_engine(kind=None):
        captured["kind"] = kind
        return FakeTTS()

    monkeypatch.setattr(pl.tts, "get_engine", fake_get_engine)

    class FakeLip:
        def generate(
            self, *, avatar_path, audio_path, out_path, fps, job_id=None,
            expression_scale=None, still_mode=None, preprocess=None,
        ):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"mp4")

    # pipeline.get_engine now takes a per-job kind (R4); capture for assertions.
    def fake_lipsync_get_engine(kind=None):
        captured["lipsync_kind"] = kind
        return FakeLip()

    monkeypatch.setattr(pl, "get_engine", fake_lipsync_get_engine)
    monkeypatch.setattr(upscale, "maybe_restore", lambda **kw: True)


def test_pipeline_selects_job_engine_and_threads_clone(monkeypatch, tmp_path):
    job = {
        "job_id": "j1", "status": "queued", "text": "привет", "language": "ru",
        "voice": "Claribel Dervla", "avatar_id": "", "avatar_mode": "image",
        "upscale": "off", "tts_engine": "xtts", "voice_sample": "ref.wav",
        "req_hash": "h",
    }
    calls, captured = {}, {}
    _wire(monkeypatch, tmp_path, job, calls=calls, captured=captured)

    pl.run_pipeline("j1")

    # engine is chosen from the JOB field, not settings.tts_engine
    assert captured["kind"] == "xtts"
    # the clone reference is resolved and threaded through to the engine
    assert calls["speaker_wav"] == tmp_path / "ref.wav"
    assert calls["voice"] == "Claribel Dervla" and calls["language"] == "ru"
    assert captured["updates"]["status"] == "done"


def test_pipeline_no_clone_passes_none(monkeypatch, tmp_path):
    job = {
        "job_id": "j2", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "image",
        "upscale": "off", "tts_engine": "silero", "voice_sample": "",
        "req_hash": "h",
    }
    calls, captured = {}, {}
    _wire(monkeypatch, tmp_path, job, calls=calls, captured=captured)

    pl.run_pipeline("j2")

    assert captured["kind"] == "silero"
    assert calls["speaker_wav"] is None


def test_pipeline_sadtalker_skips_idle_loop_from_job_field(monkeypatch, tmp_path):
    # R4: when SadTalker is the persisted engine for THIS job, run_pipeline must
    # skip the R1 idle-loop (LivePortrait), AND that decision must come from the
    # JOB record, not the worker's live settings — so a LIPSYNC_ENGINE flip mid-
    # TTL doesn't render a queued job under the wrong engine. Drive via the job
    # field with settings deliberately set to the OTHER engine to lock both in.
    job = {
        "job_id": "js", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "video",
        "upscale": "off", "tts_engine": "silero", "voice_sample": "",
        "lipsync_engine": "sadtalker", "req_hash": "h",
    }
    calls, captured = {}, {}
    _wire(monkeypatch, tmp_path, job, calls=calls, captured=captured)

    idle_calls = []
    monkeypatch.setattr(pl, "resolve_driving_avatar", lambda p, **kw: idle_calls.append(kw) or p)
    # Settings deliberately stays musetalk — the job field must win.
    monkeypatch.setattr(settings, "lipsync_engine", "musetalk")

    pl.run_pipeline("js")

    assert idle_calls == []  # idle-loop skipped for sadtalker (per the job field)
    assert captured["lipsync_kind"] == "sadtalker"  # engine chosen by job field
    assert captured["updates"]["status"] == "done"


def test_pipeline_musetalk_runs_idle_loop_from_job_field(monkeypatch, tmp_path):
    # Complementary: under the default (musetalk) engine R1 idle-loop IS invoked.
    # Again drive via the job field with settings set to the OTHER engine.
    job = {
        "job_id": "jm", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "video",
        "upscale": "off", "tts_engine": "silero", "voice_sample": "",
        "lipsync_engine": "musetalk", "req_hash": "h",
    }
    calls, captured = {}, {}
    _wire(monkeypatch, tmp_path, job, calls=calls, captured=captured)

    idle_calls = []
    monkeypatch.setattr(pl, "resolve_driving_avatar", lambda p, **kw: idle_calls.append(kw) or p)
    monkeypatch.setattr(settings, "lipsync_engine", "sadtalker")

    pl.run_pipeline("jm")

    assert len(idle_calls) == 1
    assert captured["lipsync_kind"] == "musetalk"


def test_pipeline_runs_gaze_when_job_field_on(monkeypatch, tmp_path):
    """R7-gaze: when `gaze_pass=='on'` on the job hash, run_pipeline calls
    apply_gaze_pass between upscale and done. Decision comes from the JOB
    record (not settings) so a mid-TTL env flip can't desync API-priced cache
    from the actual render — same precedent as R4 lipsync_engine routing."""
    job = {
        "job_id": "jg", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "image",
        "upscale": "off", "tts_engine": "silero", "voice_sample": "",
        "lipsync_engine": "musetalk", "req_hash": "h",
        "gaze_pass": "on",
    }
    calls, captured = {}, {}
    _wire(monkeypatch, tmp_path, job, calls=calls, captured=captured)

    gaze_calls = []
    def fake_gaze(video_in, audio_path, *, job_id=""):
        gaze_calls.append({"video": video_in, "audio": audio_path, "job_id": job_id})
        return True
    # Patch the lazy import target.
    from app.pipeline import gaze as gaze_mod
    monkeypatch.setattr(gaze_mod, "apply_gaze_pass", fake_gaze)
    # The pipeline imports lazily via `from .gaze import apply_gaze_pass` —
    # patching the module attribute makes the in-function import resolve to
    # the fake.
    monkeypatch.setattr(settings, "gaze_pass", "off")  # ensure JOB field wins

    pl.run_pipeline("jg")

    assert len(gaze_calls) == 1
    assert gaze_calls[0]["job_id"] == "jg"
    assert captured["updates"]["status"] == "done"


def test_pipeline_skips_gaze_when_job_field_off(monkeypatch, tmp_path):
    """Complementary pin: gaze_pass='off' on the job → no apply_gaze_pass call,
    even when settings.gaze_pass='on' (env flipped mid-TTL)."""
    job = {
        "job_id": "jx", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "image",
        "upscale": "off", "tts_engine": "silero", "voice_sample": "",
        "lipsync_engine": "musetalk", "req_hash": "h",
        "gaze_pass": "off",
    }
    calls, captured = {}, {}
    _wire(monkeypatch, tmp_path, job, calls=calls, captured=captured)

    gaze_calls = []
    from app.pipeline import gaze as gaze_mod
    monkeypatch.setattr(
        gaze_mod, "apply_gaze_pass",
        lambda *a, **k: (gaze_calls.append(a) or True),
    )
    monkeypatch.setattr(settings, "gaze_pass", "on")

    pl.run_pipeline("jx")

    assert gaze_calls == []  # job field off wins over env on


def test_pipeline_pre_r4_job_falls_back_to_musetalk(monkeypatch, tmp_path):
    # A job created before R4 has no lipsync_engine field and was hashed without
    # it. Even if settings.lipsync_engine is now 'sadtalker', the pipeline must
    # treat that absent field as musetalk (the only pre-R4 engine, matching the
    # old hash) — not silently render it under SadTalker.
    job = {
        "job_id": "jp", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "image",
        "upscale": "off", "tts_engine": "silero", "voice_sample": "",
        # no lipsync_engine field
        "req_hash": "h",
    }
    calls, captured = {}, {}
    _wire(monkeypatch, tmp_path, job, calls=calls, captured=captured)

    monkeypatch.setattr(settings, "lipsync_engine", "sadtalker")

    pl.run_pipeline("jp")

    assert captured["lipsync_kind"] == "musetalk"
