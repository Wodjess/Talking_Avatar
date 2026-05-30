"""R4 SadTalker engine tests (no GPU / no torch / no SadTalker install).

Exercise the LipSyncEngine factory branch and the SadTalker subprocess driver's
command construction + output handling. The model runs in an isolated venv we
never invoke here, and cv2-dependent source prep is stubbed, so these stay
dependency-free.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import settings
from app.pipeline import lipsync
from app.pipeline.sadtalker_engine import SadTalkerEngine


@pytest.fixture(autouse=True)
def _reset_engine():
    # Lip-sync engines are cached per-kind process-wide; clear between tests so a
    # monkeypatched setting can't leak a warmed instance across cases.
    lipsync._engines.clear()
    yield
    lipsync._engines.clear()


def test_factory_returns_sadtalker_by_kind(monkeypatch):
    # warmup() asserts the install/weights exist (absent on the test host).
    monkeypatch.setattr(SadTalkerEngine, "warmup", lambda self: None)
    eng = lipsync.get_engine("sadtalker")
    assert eng.name == "sadtalker"
    assert lipsync.get_engine("sadtalker") is eng  # cached per-kind


def test_factory_kind_defaults_to_settings(monkeypatch):
    monkeypatch.setattr(settings, "lipsync_engine", "sadtalker")
    monkeypatch.setattr(SadTalkerEngine, "warmup", lambda self: None)
    eng = lipsync.get_engine()  # no kind -> falls back to settings
    assert eng.name == "sadtalker"


def test_factory_unknown_raises():
    with pytest.raises(ValueError):
        lipsync.get_engine("nope")


def test_warmup_fails_fast_on_missing_install(monkeypatch, tmp_path):
    # Point the engine at empty paths; warmup must raise a clear error rather than
    # let jobs die one-by-one with cryptic subprocess failures.
    monkeypatch.setattr(settings, "sadtalker_enhancer", "")
    monkeypatch.setattr(settings, "sadtalker_repo_dir", tmp_path / "nope")
    monkeypatch.setattr(settings, "sadtalker_venv_python", tmp_path / "nopy")
    with pytest.raises(RuntimeError, match="SadTalker install incomplete"):
        SadTalkerEngine().warmup()


def test_warmup_rejects_unprovisioned_enhancer(monkeypatch):
    # SadTalker's built-in --enhancer (gfpgan/RestoreFormer) needs weights we
    # deliberately don't bake; warmup must reject it loudly so it can't trigger
    # a silent mid-job fetch on the shared prod GPU.
    monkeypatch.setattr(settings, "sadtalker_enhancer", "gfpgan")
    with pytest.raises(RuntimeError, match="SADTALKER_ENHANCER"):
        SadTalkerEngine().warmup()


def _stub_prepare(monkeypatch, src: Path):
    monkeypatch.setattr(
        SadTalkerEngine, "_prepare_source",
        lambda self, avatar_path, workdir, jlog: src,
    )


def _fake_run_factory(captured, *, rc=0, write=True, name="2026_01_01_00.00.00.mp4"):
    def fake_run(cmd, capture_output, text, env, timeout):
        captured["cmd"] = cmd
        captured["env"] = env
        result_dir = Path(cmd[cmd.index("--result_dir") + 1])
        if write:
            result_dir.mkdir(parents=True, exist_ok=True)
            (result_dir / name).write_bytes(b"\x00fakemp4")
        return SimpleNamespace(returncode=rc, stdout="generated", stderr="")

    return fake_run


def _gen(monkeypatch, tmp_path, captured, **run_kw):
    """Run SadTalkerEngine.generate with a stubbed subprocess + source prep."""
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    src = tmp_path / "source.png"
    src.write_bytes(b"img")
    _stub_prepare(monkeypatch, src)
    import app.pipeline.sadtalker_engine as se

    monkeypatch.setattr(se.subprocess, "run", _fake_run_factory(captured, **run_kw))

    audio = tmp_path / "a.wav"
    audio.write_bytes(b"wav")
    out = tmp_path / "out.mp4"
    SadTalkerEngine().generate(
        avatar_path=tmp_path / "av.png", audio_path=audio,
        out_path=out, fps=25, job_id="j1",
    )
    return out


def test_builds_command_and_moves_output(monkeypatch, tmp_path):
    captured = {}
    out = _gen(monkeypatch, tmp_path, captured)
    cmd = captured["cmd"]
    assert "--driven_audio" in cmd and "--source_image" in cmd and "--result_dir" in cmd
    assert cmd[cmd.index("--size") + 1] == str(settings.sadtalker_size)
    assert cmd[cmd.index("--preprocess") + 1] == settings.sadtalker_preprocess
    # offline env is forced; the launcher knows where the SadTalker repo lives.
    assert captured["env"]["HF_HUB_OFFLINE"] == "1"
    assert captured["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert "SadTalker" in captured["env"]["SADTALKER_REPO"]
    # the produced mp4 is moved to the requested out_path and the workdir cleaned.
    assert out.exists() and out.stat().st_size > 0
    assert not (tmp_path / "video" / "_sadwork_j1").exists()


def test_still_default_off_enhancer_off(monkeypatch, tmp_path):
    # conftest forces DEVICE=cpu for the session; pin cuda here to assert the
    # GPU path omits --cpu (the cpu path is covered by the next test).
    monkeypatch.setattr(settings, "device", "cuda")
    captured = {}
    _gen(monkeypatch, tmp_path, captured)
    assert "--still" not in captured["cmd"]
    assert "--enhancer" not in captured["cmd"]
    assert "--cpu" not in captured["cmd"]


def test_still_and_enhancer_flags(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "sadtalker_still", True)
    monkeypatch.setattr(settings, "sadtalker_enhancer", "gfpgan")
    monkeypatch.setattr(settings, "device", "cpu")
    captured = {}
    _gen(monkeypatch, tmp_path, captured)
    cmd = captured["cmd"]
    assert "--still" in cmd
    assert cmd[cmd.index("--enhancer") + 1] == "gfpgan"
    assert "--cpu" in cmd  # device != cuda


def test_prepare_source_unsupported_suffix(monkeypatch, tmp_path):
    # Pure-logic error branch — guard against silently accepting non-image/video
    # avatars. cv2 is absent on the test host; stub it so the in-function import
    # succeeds and the suffix check fires.
    import logging
    import sys
    import types

    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace())
    bogus = tmp_path / "weird.bin"
    bogus.write_bytes(b"")
    with pytest.raises(RuntimeError, match="unsupported avatar type"):
        SadTalkerEngine()._prepare_source(bogus, tmp_path, logging.getLogger("t"))


def test_prepare_source_unreadable_image(monkeypatch, tmp_path):
    # cv2.imread returns None on a corrupt/unreadable file -> engine must raise
    # a clear error, not crash deeper with a NoneType attribute access.
    import logging
    import sys
    import types

    fake_cv2 = types.SimpleNamespace(imread=lambda path: None)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="could not read image avatar"):
        SadTalkerEngine()._prepare_source(bad, tmp_path, logging.getLogger("t"))


def test_warmup_fails_fast_on_missing_ref_eyeblink(monkeypatch, tmp_path):
    # R6.a: a configured ref_eyeblink path MUST exist; surface the misconfig at
    # warmup rather than fail every job mid-render.
    monkeypatch.setattr(settings, "sadtalker_enhancer", "")
    monkeypatch.setattr(settings, "sadtalker_repo_dir", tmp_path / "nope")
    monkeypatch.setattr(settings, "sadtalker_venv_python", tmp_path / "nopy")
    monkeypatch.setattr(settings, "sadtalker_ref_eyeblink", str(tmp_path / "ghost.mp4"))
    with pytest.raises(RuntimeError, match="ghost.mp4"):
        SadTalkerEngine().warmup()


def test_ref_eyeblink_arg_threaded_through(monkeypatch, tmp_path):
    # R6.a: when set, --ref_eyeblink <abs path> is appended to the SadTalker cmd.
    blink_ref = tmp_path / "blink_ref.mp4"
    blink_ref.write_bytes(b"\x00fakemp4")
    monkeypatch.setattr(settings, "sadtalker_ref_eyeblink", str(blink_ref))
    captured = {}
    _gen(monkeypatch, tmp_path, captured)
    cmd = captured["cmd"]
    assert "--ref_eyeblink" in cmd
    idx = cmd.index("--ref_eyeblink") + 1
    # Absolute path (resolved) so SadTalker's repo-cwd doesn't reinterpret it.
    assert Path(cmd[idx]).is_absolute()
    assert Path(cmd[idx]).resolve() == blink_ref.resolve()


def test_no_ref_eyeblink_arg_when_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "sadtalker_ref_eyeblink", "")
    captured = {}
    _gen(monkeypatch, tmp_path, captured)
    assert "--ref_eyeblink" not in captured["cmd"]


def test_no_output_raises(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    src = tmp_path / "source.png"
    src.write_bytes(b"img")
    _stub_prepare(monkeypatch, src)
    import app.pipeline.sadtalker_engine as se

    monkeypatch.setattr(se.subprocess, "run", _fake_run_factory(captured, rc=1, write=False))
    (tmp_path / "a.wav").write_bytes(b"wav")
    with pytest.raises(RuntimeError, match="SadTalker produced no output"):
        SadTalkerEngine().generate(
            avatar_path=tmp_path / "av.png", audio_path=tmp_path / "a.wav",
            out_path=tmp_path / "out.mp4", fps=25, job_id="j2",
        )
