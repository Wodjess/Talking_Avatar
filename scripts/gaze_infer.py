"""R7-gaze: mediapipe FaceMesh microsaccade pass for the talking-avatar
post-pipeline.

Runs INSIDE /opt/gaze-venv (mediapipe pins numpy<2 + a specific protobuf;
the worker's system stack can't carry them without breaking other deps).
Called by app/pipeline/gaze.py via subprocess — never imported into the
worker proper.

Inputs (CLI):
  --input  <path>   input mp4 (the lip-synced + GFPGAN-restored video)
  --audio  <path>   original TTS audio (optional; muxed back in if present)
  --output <path>   output mp4 path (caller atomic-swaps it onto --input)
  --max-shift-px N  hard cap on iris displacement (default 3)

Algorithm:
  Frame-by-frame:
    1. mediapipe FaceMesh (refine_landmarks=True) → 478 landmarks incl.
       5 iris landmarks per eye (indices 468-472 right, 473-477 left).
    2. iris CENTER per eye = mean of (468..472) and (473..477).
    3. Saccade target = smoothed random walk in 2D, updated every
       0.5-1.5s, low-passed with a 1-pole IIR (lerp factor 0.15).
    4. Per-frame iris shift = clip(target - current_iris, -max_shift_px,
       max_shift_px).
    5. Warp ONLY the iris disk (radius ~ eye_width * 0.25, feathered
       Gaussian alpha) — eyelids and sclera stay put so the effect reads
       as gaze, not whole-eye drift.

A frame with no detected face is passed through unchanged. The same is true
of single-frame detection drops (no interpolation across the gap; we trust
the next frame's detection rather than synthesise positions). This is
INTENTIONAL — interpolated warps look worse than a held frame, per the R6.b
roadmap note.

Re-mux: ffmpeg copies the video stream from a temp avi to the final mp4 with
`-c:v libx264 -pix_fmt yuv420p -crf 18`, and copies the audio stream from
`--audio` via `-c:a aac -b:a 128k`. The original mp4's bitrate is honoured
via `-crf 18` (visually-lossless for face crops at our resolutions).
"""
from __future__ import annotations

import argparse
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# numpy is a venv-shared dependency (we install --system-site-packages).
import numpy as np

# cv2 / mediapipe are venv-LOCAL. If either is missing we exit non-zero with
# a clear message — the wrapper (app/pipeline/gaze.py) treats that as "skip".
try:
    import cv2  # noqa: F401 — installed in the gaze venv
except ImportError as e:  # pragma: no cover — surfaced as subprocess stderr
    print(f"gaze_infer: opencv-python missing in venv: {e}", file=sys.stderr)
    sys.exit(2)
try:
    import mediapipe as mp  # noqa: F401
except ImportError as e:  # pragma: no cover
    print(f"gaze_infer: mediapipe missing in venv: {e}", file=sys.stderr)
    sys.exit(2)


# Right-eye iris indices (468..472) and left-eye iris indices (473..477)
# from mediapipe FaceMesh `refine_landmarks=True`. The first index in each
# group is the CENTER landmark; the other four are perimeter. We use the
# center directly — averaging the perimeter adds noise without precision.
_RIGHT_IRIS_CENTER = 468
_LEFT_IRIS_CENTER = 473
# Outer / inner eye-corner landmarks per eye, used to estimate eye width
# (drives the iris-disk radius). Standard FaceMesh contour indices.
_RIGHT_EYE_OUTER = 33
_RIGHT_EYE_INNER = 133
_LEFT_EYE_OUTER = 362
_LEFT_EYE_INNER = 263

# 1-pole IIR smoothing factor for the saccade target. 0.15 = slow drift,
# 0.30 = brisk; 0.15 mirrors the typical human saccade band (~3-4 Hz).
_IIR_ALPHA = 0.15
# Saccade target re-roll window in seconds — uniform [0.5, 1.5]. Faster
# than the natural fixation window (~250-500 ms) reads as nervous; slower
# than ~2s reads as dead. 0.5-1.5 matches "alive but composed".
_TARGET_MIN_SEC = 0.5
_TARGET_MAX_SEC = 1.5
# Iris disk radius as a fraction of eye width. 0.25 covers the iris+pupil
# without bleeding into the sclera (eye_width ≈ 2.5× iris_diameter).
_IRIS_RADIUS_FRAC = 0.25


def _iris_disk_mask(h: int, w: int, cx: float, cy: float, radius: float) -> "np.ndarray":
    """Feathered (Gaussian) alpha mask for a small disk centered at (cx,cy).

    Output is float32 [0..1] of shape (h, w, 1). The Gaussian sigma is half
    the radius so most of the disk is opaque with a 1-2 px feathered edge.
    Bounded to the image — out-of-frame iris (face partially off-screen) just
    truncates the mask, no warp escapes the frame.
    """
    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    sigma = max(0.5, radius / 2.0)
    mask = np.exp(-dist2 / (2.0 * sigma * sigma))
    return mask.astype(np.float32)[..., None]


def _warp_iris_region(
    frame: "np.ndarray",
    iris_x: float, iris_y: float,
    eye_width: float,
    shift_x: float, shift_y: float,
) -> "np.ndarray":
    """Apply a translation warp to a small disk around (iris_x, iris_y).

    The disk's pixels are sampled from (iris_x+shift_x, iris_y+shift_y) and
    blended back over the original with the Gaussian mask. Pixels outside
    the disk are untouched, so eyelids/sclera stay put.

    Returns a new frame (the input is not mutated).
    """
    import cv2  # local re-import: keeps the top-level import error path clean

    h, w = frame.shape[:2]
    radius = max(2.0, eye_width * _IRIS_RADIUS_FRAC)
    # Bounding box for the disk + a 2px guard so the warp can sample edge
    # pixels without OOB. We crop, warp the crop, blend back — much cheaper
    # than running the warp on the full frame.
    x0 = max(0, int(math.floor(iris_x - radius - 2)))
    x1 = min(w, int(math.ceil(iris_x + radius + 2)))
    y0 = max(0, int(math.floor(iris_y - radius - 2)))
    y1 = min(h, int(math.ceil(iris_y + radius + 2)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return frame  # iris too close to edge / face partially off-frame

    region = frame[y0:y1, x0:x1]
    # Translate the region by (-shift_x, -shift_y): cv2.warpAffine SAMPLES
    # from the source. Border = replicate so the disk's edge pixels are
    # filled with the original (not black) when the shift drags new content
    # from outside the crop.
    M = np.float32([[1, 0, -shift_x], [0, 1, -shift_y]])
    warped = cv2.warpAffine(
        region, M, (region.shape[1], region.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    # Build the mask in the cropped coord space.
    mask = _iris_disk_mask(
        region.shape[0], region.shape[1],
        iris_x - x0, iris_y - y0, radius,
    )
    blended = region.astype(np.float32) * (1.0 - mask) + warped.astype(np.float32) * mask
    out = frame.copy()
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


class _SaccadeGenerator:
    """Smoothed 2D random walk for the saccade target.

    Frame N's target = previous_target * (1 - α) + sampled_target * α,
    where sampled_target is re-rolled every [_TARGET_MIN_SEC,_TARGET_MAX_SEC].
    Output is a (dx, dy) tuple in PIXELS, clipped to ±max_shift.
    """

    def __init__(self, fps: float, max_shift_px: float, rng: random.Random):
        self.fps = max(1.0, float(fps))
        self.max_shift = float(max_shift_px)
        self.rng = rng
        # Current smoothed value (drifts toward _sampled).
        self._cur_x = 0.0
        self._cur_y = 0.0
        # Re-rolled target.
        self._sampled_x = 0.0
        self._sampled_y = 0.0
        self._frames_until_reroll = 0
        self._reroll()

    def _reroll(self) -> None:
        # Uniform inside the disk of radius max_shift (rejection sampling on
        # a 2× square; cheap and avoids the polar-bias of (r, θ) sampling).
        while True:
            x = self.rng.uniform(-self.max_shift, self.max_shift)
            y = self.rng.uniform(-self.max_shift, self.max_shift)
            if x * x + y * y <= self.max_shift * self.max_shift:
                self._sampled_x, self._sampled_y = x, y
                break
        dur = self.rng.uniform(_TARGET_MIN_SEC, _TARGET_MAX_SEC)
        self._frames_until_reroll = max(1, int(dur * self.fps))

    def next(self) -> "tuple[float, float]":
        if self._frames_until_reroll <= 0:
            self._reroll()
        self._frames_until_reroll -= 1
        # 1-pole IIR low-pass toward the sampled target.
        self._cur_x = self._cur_x * (1 - _IIR_ALPHA) + self._sampled_x * _IIR_ALPHA
        self._cur_y = self._cur_y * (1 - _IIR_ALPHA) + self._sampled_y * _IIR_ALPHA
        return self._cur_x, self._cur_y


def _process_video(
    input_path: Path, output_path: Path, audio_path: "Path | None",
    max_shift_px: int,
) -> int:
    import cv2

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"gaze_infer: cannot open {input_path}", file=sys.stderr)
        return 3
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if w <= 0 or h <= 0 or nframes <= 0:
        cap.release()
        print(f"gaze_infer: bad video metadata w={w} h={h} n={nframes}", file=sys.stderr)
        return 3

    # FaceMesh in static_image_mode=False uses tracking across frames — much
    # faster than re-detecting per frame, and the iris landmarks stay stable.
    facemesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,  # adds the 10 iris landmarks (468..477)
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Deterministic per-input rng so the same input + max_shift renders the
    # same saccade trajectory — useful for reproducible dedup and reels.
    seed = int.from_bytes(str(input_path).encode("utf-8")[:8] or b"\x00", "big")
    saccade = _SaccadeGenerator(fps=fps, max_shift_px=max_shift_px, rng=random.Random(seed))

    # Write a temp avi (lossless) then re-encode to mp4 in the final mux step
    # so audio + video re-encoding happens once. AVI/RAWVIDEO is huge but
    # fast and bit-exact; the mp4 encode below shrinks it.
    raw_tmp = output_path.parent / f".{output_path.name}.rgb.tmp.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(raw_tmp), fourcc, fps, (w, h), isColor=True)
    if not writer.isOpened():
        cap.release()
        facemesh.close()
        print("gaze_infer: cv2.VideoWriter could not open", file=sys.stderr)
        return 3

    processed = 0
    detected = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # mediapipe wants RGB; OpenCV gives BGR.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = facemesh.process(rgb)
            rgb.flags.writeable = True

            out_frame = frame
            if res.multi_face_landmarks:
                detected += 1
                lm = res.multi_face_landmarks[0].landmark
                shift_x, shift_y = saccade.next()
                # Clamp to max_shift (the IIR low-pass slows convergence so
                # this is usually a no-op; the bound is defensive).
                shift_x = max(-max_shift_px, min(max_shift_px, shift_x))
                shift_y = max(-max_shift_px, min(max_shift_px, shift_y))
                for center_idx, outer_idx, inner_idx in (
                    (_RIGHT_IRIS_CENTER, _RIGHT_EYE_OUTER, _RIGHT_EYE_INNER),
                    (_LEFT_IRIS_CENTER, _LEFT_EYE_OUTER, _LEFT_EYE_INNER),
                ):
                    cx = lm[center_idx].x * w
                    cy = lm[center_idx].y * h
                    ox = lm[outer_idx].x * w
                    oy = lm[outer_idx].y * h
                    ix = lm[inner_idx].x * w
                    iy = lm[inner_idx].y * h
                    eye_width = math.hypot(ix - ox, iy - oy)
                    if eye_width < 4.0:
                        continue  # face too far / occluded
                    out_frame = _warp_iris_region(
                        out_frame, cx, cy, eye_width, shift_x, shift_y,
                    )
            writer.write(out_frame)
            processed += 1
    finally:
        cap.release()
        writer.release()
        facemesh.close()

    if processed == 0:
        raw_tmp.unlink(missing_ok=True)
        print("gaze_infer: zero frames processed", file=sys.stderr)
        return 3

    # ffmpeg final mux: re-encode MJPG → H.264, attach the original audio
    # if provided. -shortest stops on whichever stream ends first so a
    # rounding-mismatch in the source A/V durations doesn't produce a
    # frozen-frame tail.
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(raw_tmp),
    ]
    if audio_path and audio_path.exists():
        cmd += ["-i", str(audio_path)]
        cmd += [
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "aac", "-b:a", "128k", "-shortest",
        ]
    else:
        cmd += [
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        ]
    cmd.append(str(output_path))

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=180)
    except subprocess.CalledProcessError as e:
        print(f"gaze_infer: ffmpeg mux failed: {e.stderr[:500]}", file=sys.stderr)
        raw_tmp.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        return 4
    except subprocess.TimeoutExpired:
        print("gaze_infer: ffmpeg mux timed out", file=sys.stderr)
        raw_tmp.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        return 4
    finally:
        raw_tmp.unlink(missing_ok=True)

    print(
        f"gaze_infer: processed={processed} detected={detected} "
        f"({100.0 * detected / max(1, processed):.1f}%) -> {output_path}",
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--audio", required=False, type=Path, default=None)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--max-shift-px", type=int, default=3)
    args = ap.parse_args()

    if args.max_shift_px <= 0:
        # 0 makes the pass a no-op; treat as a misconfig and skip rather than
        # write an identical mp4 (caller would then think the pass ran).
        print("gaze_infer: max-shift-px must be > 0", file=sys.stderr)
        return 5
    if not args.input.exists():
        print(f"gaze_infer: input mp4 not found at {args.input}", file=sys.stderr)
        return 5

    return _process_video(
        input_path=args.input,
        output_path=args.output,
        audio_path=args.audio,
        max_shift_px=args.max_shift_px,
    )


if __name__ == "__main__":
    sys.exit(main())
