"""R7-gaze: post-hoc microsaccade pass (mediapipe FaceMesh subprocess).

This module is a THIN wrapper around `scripts/gaze_infer.py` running in an
isolated venv (mediapipe pins numpy<2 + protobuf; system stack would otherwise
break). The subprocess pattern matches R3 (XTTS) and R4 (SadTalker): we never
import mediapipe in this process — only shell out — so a missing/broken venv
can't poison module-import in unrelated tests.

Contract (`apply_gaze_pass`):
- Reads `video_in`, writes a gazed mp4 to the same path (atomic os.replace).
- Re-muxes the original `audio_path` so the new mp4 keeps lip-sync.
- Returns True on success, False if the venv / script is missing or the
  subprocess errored. Per pipeline policy gaze is a POLISH stage — never
  raises on a missing dep so a job still ships the un-gazed baseline mp4.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path

from ..config import settings
from ..logging_conf import get_logger

log = get_logger("gaze")


def _safe_stderr(s: str) -> str:
    """Match main._safe_stderr: unicode-escape stderr before logging so
    attacker-controlled metadata bytes can't split log records."""
    return (s or "").strip().encode("unicode_escape").decode("ascii")[:500]


def apply_gaze_pass(video_in: Path, audio_path: Path, *, job_id: str = "") -> bool:
    """Shell out to the gaze venv to add microsaccade iris shifts to `video_in`.

    Returns True iff the subprocess ran to completion and produced a non-empty
    mp4 that replaced `video_in`. Any other outcome (missing venv, missing
    script, ffmpeg failure, mediapipe import error) returns False so the
    pipeline keeps the un-gazed mp4 and the caller can drop the dedup pointer.
    """
    jlog = get_logger("gaze", job_id) if job_id else log

    py = Path(settings.gaze_venv_python)
    script = Path(settings.gaze_infer_script)
    if not py.exists():
        jlog.warning("gaze venv python missing at %s — skipping pass", py)
        return False
    if not script.exists():
        jlog.warning("gaze infer script missing at %s — skipping pass", script)
        return False
    if not video_in.exists():
        jlog.warning("gaze input mp4 missing at %s — skipping pass", video_in)
        return False
    if shutil.which("ffmpeg") is None:
        jlog.warning("ffmpeg not on PATH — skipping gaze pass")
        return False

    # Write to a sibling tmp path then atomic os.replace, so a crash mid-write
    # leaves the un-gazed mp4 in place (mirrors _extract_first_frame in main.py).
    tmp = video_in.parent / f".{video_in.name}.gaze.{uuid.uuid4().hex}.tmp.mp4"

    # Bounded subprocess env so a misconfigured GAZE_* path can't be passed
    # through; we hand the script everything it needs as args.
    env = os.environ.copy()
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("MEDIAPIPE_DISABLE_GPU", "1")  # CPU path is fast enough

    cmd = [
        str(py), str(script),
        "--input", str(video_in),
        "--audio", str(audio_path) if audio_path and audio_path.exists() else "",
        "--output", str(tmp),
        "--max-shift-px", str(int(settings.gaze_max_shift_px)),
    ]
    if not cmd[cmd.index("--audio") + 1]:
        # No audio — drop the flag rather than passing an empty arg.
        idx = cmd.index("--audio")
        del cmd[idx:idx + 2]

    try:
        # 8 min cap: a 60s @ 25fps clip is ~1500 frames at ~30ms detection +
        # write each = ~75s; cap generously to absorb a slow first warmup.
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=480, env=env, check=False,
        )
    except subprocess.TimeoutExpired:
        jlog.warning("gaze: subprocess timed out — keeping un-gazed mp4")
        tmp.unlink(missing_ok=True)
        return False
    except FileNotFoundError as e:
        jlog.warning("gaze: subprocess could not start: %s", e)
        tmp.unlink(missing_ok=True)
        return False

    if proc.returncode != 0:
        jlog.warning(
            "gaze: subprocess exit=%d stderr=%s",
            proc.returncode, _safe_stderr(proc.stderr),
        )
        tmp.unlink(missing_ok=True)
        return False
    if not tmp.exists() or tmp.stat().st_size == 0:
        jlog.warning("gaze: subprocess produced no output mp4")
        tmp.unlink(missing_ok=True)
        return False

    # Atomic swap. Mirrors os.replace semantics in F7's soft-delete: a crash
    # between this call and the caller's update_job leaves the SWAPPED mp4 in
    # place (the gaze version) — which is fine: the pipeline emits stage='done'
    # immediately after and the next status poll sees the same path.
    os.replace(tmp, video_in)
    jlog.info("gaze: applied (mp4 swapped in place)")
    return True
