"""R7-gaze: unit tests for app/pipeline/gaze.py (subprocess wrapper).

We never run mediapipe here — it lives in /opt/gaze-venv on the box, not on
the mac dev host. These tests pin the SHAPE of the subprocess call (cmd args,
atomic swap, log-on-failure) using monkeypatched subprocess.run + a stubbed
venv layout under tmp_path. Behavioural test (does the warp actually shift
the iris) runs on box manually post-deploy.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


@pytest.fixture()
def gaze_box(monkeypatch, tmp_path):
    """Pretend /opt/gaze-venv + scripts/gaze_infer.py exist on disk so the
    pre-flight checks pass; monkeypatch settings to point at the fake paths."""
    from app.config import settings

    venv_py = tmp_path / "gaze-venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("#!/usr/bin/env python\n")
    script = tmp_path / "gaze_infer.py"
    script.write_text("# stub\n")

    monkeypatch.setattr(settings, "gaze_venv_python", venv_py)
    monkeypatch.setattr(settings, "gaze_infer_script", script)
    monkeypatch.setattr(settings, "gaze_max_shift_px", 3)

    in_mp4 = tmp_path / "in.mp4"
    in_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")  # tiny mp4 sig
    audio = tmp_path / "in.wav"
    audio.write_bytes(b"RIFF\x00")
    return {"venv_py": venv_py, "script": script, "in_mp4": in_mp4, "audio": audio}


def _ok_run(out_mp4_bytes: bytes = b"\x00\x00\x00\x18ftypmp42\x00\x01"):
    """Return a fake subprocess.run that writes a non-empty mp4 to --output."""
    def fake(cmd, *args, **kw):
        out = Path(cmd[cmd.index("--output") + 1])
        out.write_bytes(out_mp4_bytes)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
    return fake


def test_apply_gaze_pass_swaps_mp4_on_success(monkeypatch, gaze_box):
    from app.pipeline import gaze

    # ffmpeg presence is checked via shutil.which — pretend it's there.
    monkeypatch.setattr(gaze.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(gaze.subprocess, "run", _ok_run(b"\x00\x00\x00\x18ftypmp42\x42\x42"))

    ok = gaze.apply_gaze_pass(gaze_box["in_mp4"], gaze_box["audio"], job_id="t1")
    assert ok is True
    # The original mp4 was swapped — content should now be the subprocess output.
    assert gaze_box["in_mp4"].read_bytes() == b"\x00\x00\x00\x18ftypmp42\x42\x42"
    # No leftover .gaze.tmp files in the dir.
    assert not any(p.name.startswith(".") and ".gaze." in p.name for p in gaze_box["in_mp4"].parent.iterdir())


def test_apply_gaze_pass_missing_venv_returns_false(monkeypatch, tmp_path):
    """A misconfigured deploy (env=on, venv not provisioned) skips silently
    rather than blowing up the job — the un-gazed mp4 is what ships."""
    from app.config import settings
    from app.pipeline import gaze

    monkeypatch.setattr(settings, "gaze_venv_python", tmp_path / "nope" / "python")
    monkeypatch.setattr(settings, "gaze_infer_script", tmp_path / "nope.py")
    in_mp4 = tmp_path / "x.mp4"
    in_mp4.write_bytes(b"orig")

    ok = gaze.apply_gaze_pass(in_mp4, tmp_path / "x.wav", job_id="t2")
    assert ok is False
    # mp4 untouched.
    assert in_mp4.read_bytes() == b"orig"


def test_apply_gaze_pass_subprocess_failure_keeps_original(monkeypatch, gaze_box):
    """A non-zero exit from the venv script (mediapipe import error,
    bad-input etc.) returns False AND leaves the original mp4 intact."""
    from app.pipeline import gaze

    monkeypatch.setattr(gaze.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    orig_bytes = gaze_box["in_mp4"].read_bytes()

    def fake(cmd, *args, **kw):
        # Subprocess error: write nothing to --output, return non-zero.
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom")
    monkeypatch.setattr(gaze.subprocess, "run", fake)

    ok = gaze.apply_gaze_pass(gaze_box["in_mp4"], gaze_box["audio"], job_id="t3")
    assert ok is False
    assert gaze_box["in_mp4"].read_bytes() == orig_bytes


def test_apply_gaze_pass_timeout_returns_false(monkeypatch, gaze_box):
    """A runaway subprocess (mediapipe hang) is caught; un-gazed mp4 kept."""
    from app.pipeline import gaze

    monkeypatch.setattr(gaze.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def fake(cmd, *args, **kw):
        raise subprocess.TimeoutExpired(cmd, timeout=480)
    monkeypatch.setattr(gaze.subprocess, "run", fake)

    ok = gaze.apply_gaze_pass(gaze_box["in_mp4"], gaze_box["audio"], job_id="t4")
    assert ok is False


def test_apply_gaze_pass_cmd_carries_expected_args(monkeypatch, gaze_box):
    """Pin the argv shape: --input/--audio/--output/--max-shift-px values
    match what app/pipeline/gaze.py promises so a Dockerfile/script rename
    can't silently break the wiring."""
    from app.pipeline import gaze

    monkeypatch.setattr(gaze.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    seen = {}

    def fake(cmd, *args, **kw):
        seen["cmd"] = list(cmd)
        Path(cmd[cmd.index("--output") + 1]).write_bytes(b"OK_mp4_bytes")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(gaze.subprocess, "run", fake)

    gaze.apply_gaze_pass(gaze_box["in_mp4"], gaze_box["audio"], job_id="t5")
    cmd = seen["cmd"]
    # Subprocess is the venv python — not the system one.
    assert cmd[0] == str(gaze_box["venv_py"])
    # Script comes second.
    assert cmd[1] == str(gaze_box["script"])
    # Required flags + values present.
    assert cmd[cmd.index("--input") + 1] == str(gaze_box["in_mp4"])
    assert cmd[cmd.index("--audio") + 1] == str(gaze_box["audio"])
    # max-shift-px comes from settings (3 by default in the fixture).
    assert cmd[cmd.index("--max-shift-px") + 1] == "3"


def test_apply_gaze_pass_no_audio_drops_flag(monkeypatch, gaze_box):
    """If audio_path doesn't exist (a hypothetical pre-R3 job with only the
    raw mp4 surviving), the --audio flag is OMITTED rather than passed empty —
    argparse on the venv side would otherwise treat '' as a Path('') and fail
    the existence check inside the script."""
    from app.pipeline import gaze

    monkeypatch.setattr(gaze.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    seen = {}

    def fake(cmd, *args, **kw):
        seen["cmd"] = list(cmd)
        Path(cmd[cmd.index("--output") + 1]).write_bytes(b"OK")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(gaze.subprocess, "run", fake)

    # Pass a non-existent audio path — wrapper should drop the flag.
    no_audio = gaze_box["audio"].parent / "missing.wav"
    gaze.apply_gaze_pass(gaze_box["in_mp4"], no_audio, job_id="t6")
    assert "--audio" not in seen["cmd"]
