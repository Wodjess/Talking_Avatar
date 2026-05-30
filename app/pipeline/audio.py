"""Audio helpers used between TTS and lip-sync.

Currently one helper: pad an audio file with leading and trailing silence so a
downstream engine that drives expression from audio amplitude (SadTalker; R4)
produces idle frames at clip start and end rather than snapping in and out of
speech (R6.c+d: idle-motion overlay + slack mouth on silence).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

PAD_TIMEOUT_SEC = 30


def pad_with_silence(
    in_path: Path, out_path: Path, *, lead_sec: float, tail_sec: float
) -> None:
    """Pad ``in_path`` with ``lead_sec``s leading and ``tail_sec``s trailing
    silence -> ``out_path`` (wav).

    Both values may be 0; in that case the file is copied as-is so the caller's
    downstream code can always use ``out_path`` uniformly. Pipeline.py guards
    against the no-op call to avoid the copy entirely.
    """
    in_path = Path(in_path)
    out_path = Path(out_path)
    if lead_sec < 0 or tail_sec < 0:
        raise ValueError("padding must be non-negative")
    # E1: ensure the output parent exists in both the copy branch and the
    # ffmpeg branch — the helper's caller contract is "always safe; pass
    # `out_path` to downstream code" — including in the no-op 0/0 case.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if lead_sec == 0 and tail_sec == 0:
        if in_path.resolve() != out_path.resolve():
            shutil.copyfile(in_path, out_path)
        return

    # adelay: per-channel ms list; passing two values handles both mono and
    # stereo (extra value is ignored on mono). apad: trailing silence in seconds.
    filters: list[str] = []
    if lead_sec > 0:
        ms = int(round(lead_sec * 1000))
        filters.append(f"adelay={ms}|{ms}")
    if tail_sec > 0:
        filters.append(f"apad=pad_dur={tail_sec:.3f}")
    filt = ",".join(filters)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(in_path),
        "-af", filt,
        str(out_path),
    ]
    try:
        subprocess.run(
            cmd, check=True, capture_output=True, text=True, timeout=PAD_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired as e:  # pragma: no cover — bounded by ffmpeg
        raise RuntimeError("audio silence padding timed out") from e
    except subprocess.CalledProcessError as e:
        # S4: sanitise ffmpeg's stderr before it bubbles into job.error / log
        # records. The trusted-binary clause for ffmpeg is fine, but the path
        # echoed back can carry future operator-tainted bytes; mirror the same
        # `unicode_escape` defense applied to SadTalker paths (S1).
        tainted = (e.stderr or "").strip()
        safe_tail = tainted[-500:].encode("unicode_escape").decode("ascii")
        raise RuntimeError(
            f"ffmpeg silence-padding failed (rc={e.returncode}): {safe_tail}"
        ) from e
