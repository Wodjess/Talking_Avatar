#!/usr/bin/env python3
"""Objective "aliveness" metrics for a talking-avatar clip (R0 harness).

Computes the metrics defined in docs/REALISM_ROADMAP.md §2 from a finished mp4 so
each realism round can be proven better than the last:

  * mouth_motion   - temporal std of an EYE-ALIGNED mouth crop (lip-sync present).
                     The frame is warped into a canonical face frame (eyes pinned)
                     before measuring, so translation, scale and IN-PLANE rotation
                     are removed and the number reflects lip deformation. NOTE: a
                     2D warp cannot cancel out-of-plane head rotation (yaw/pitch),
                     so a caveat note is emitted when head_motion is non-trivial.
  * head_motion    - mean per-frame landmark-centroid drift / inter-ocular dist,
                     measured only between temporally ADJACENT detected frames.
  * blink_count    - eye-aspect-ratio dips (blinks/min); ~>=1 per 5s feels human.
  * face_sharpness - variance of Laplacian on the eye-aligned face crop (anti-blur).
  * sync_offset_ms - lag between audio energy and mouth opening. SIGN: positive =
                     mouth opens BEFORE the matching audio (lips lead/early);
                     negative = mouth opens AFTER (lips late); 0 = in sync.

Landmarks come from the SAME ONNX DWPose detector already baked into the worker
image (COCO-WholeBody 133 kpts, face slice [23:91] = 68 iBUG points) so this adds
NO new dependency and never touches the proven inference path. If the detector
can't be loaded (e.g. run locally, no models), it degrades to a Haar-cascade face
box for the detector-free metrics and marks the landmark ones null.

Default device is CPU: a one-off eval must not contend for VRAM with the shared
GPU (avatar worker + any other tenants). Pass --device cuda to speed up if idle.

Usage (inside the worker container):
    python /app/scripts/eval_realism.py /path/clip.mp4 --label baseline-ru
    python /app/scripts/eval_realism.py clip.mp4 --json out.json --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# iBUG-68 indices within the DWPose face slice (kpts[23:91]).
R_EYE = list(range(36, 42))      # subject's right eye contour (image-left)
L_EYE = list(range(42, 48))      # subject's left eye contour (image-right)
MOUTH = list(range(48, 68))      # full mouth contour
MOUTH_INNER_TOP = 62             # inner upper lip centre
MOUTH_INNER_BOT = 66             # inner lower lip centre
MOUTH_CORNER_L = 48
MOUTH_CORNER_R = 54
# Rigid points for head-motion centroid: eyes + nose bridge, NO mouth/jaw (those
# move while speaking and would otherwise masquerade as head motion).
STABLE = list(range(36, 48)) + [27, 28, 29, 30]

MIN_KPT_SCORE = 0.3              # per-keypoint confidence gate
EAR_BLINK_FRAC = 0.75            # blink when EAR < frac * open-eye baseline
EAR_REOPEN_FRAC = 0.85           # must re-open above this to end a blink event

# Canonical eye-aligned face frame.
CANON = 256
RE_DST = (0.35 * CANON, 0.40 * CANON)   # subject right eye target (image-left)
LE_DST = (0.65 * CANON, 0.40 * CANON)   # subject left eye target (image-right)
MOUTH_BOX = (0.32, 0.60, 0.68, 0.85)    # x0,y0,x1,y1 as fractions of CANON
FACE_BOX = (0.20, 0.15, 0.80, 0.85)     # central face region for sharpness
HEAD_MOTION_CAVEAT = 0.003              # above this, warn about residual pose leak


# --------------------------------------------------------------------------- #
# Landmark detection
# --------------------------------------------------------------------------- #
def load_detector(musetalk_dir: Path, device: str):
    """Return (detect(frame)->face_pts[68,2]|box[4]|None, kind). Prefer the
    in-container ONNX DWPose; fall back to an OpenCV Haar face box."""
    det_path = musetalk_dir / "models" / "dwpose" / "yolox_l.onnx"
    pose_path = musetalk_dir / "models" / "dwpose" / "dw-ll_ucoco_384.onnx"
    if det_path.exists() and pose_path.exists():
        try:
            sys.path.insert(0, str(musetalk_dir))
            from musetalk.utils.dwpose_onnx.detector import DWposeDetector

            dw = DWposeDetector(str(det_path), str(pose_path), device=device)

            def _detect(frame):
                kpts, scores = dw(frame)
                if kpts is None or len(kpts) == 0:
                    return None
                face = np.asarray(kpts[0][23:91], dtype=np.float32)   # [68,2]
                sc = np.asarray(scores[0][23:91], dtype=np.float32)
                if (sc[R_EYE + L_EYE + [MOUTH_INNER_TOP, MOUTH_INNER_BOT]]
                        < MIN_KPT_SCORE).any():
                    return None
                # Reject DWPose's whole-frame fallback (when YOLOX finds no person
                # it poses a [0,0,w,h] box, scattering phantom landmarks edge-to-edge).
                h, w = frame.shape[:2]
                span = face.max(0) - face.min(0)
                if span[0] > 0.9 * w and span[1] > 0.9 * h:
                    return None
                return face

            return _detect, "dwpose-onnx"
        except Exception as e:  # noqa: BLE001 - any import/model failure -> fallback
            print(f"[warn] DWPose ONNX unavailable ({e}); using Haar fallback",
                  file=sys.stderr)

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def _detect_box(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return np.array([x, y, w, h], dtype=np.float32)   # box, not landmarks

    return _detect_box, "haar-box"


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def inter_ocular(face: np.ndarray) -> float:
    return float(np.linalg.norm(face[R_EYE].mean(0) - face[L_EYE].mean(0)))


def eye_aspect_ratio(eye: np.ndarray) -> float:
    # eye = 6 points (iBUG order): EAR = (|p2-p6|+|p3-p5|) / (2|p1-p4|)
    a = np.linalg.norm(eye[1] - eye[5])
    b = np.linalg.norm(eye[2] - eye[4])
    c = np.linalg.norm(eye[0] - eye[3])
    return float((a + b) / (2.0 * c)) if c > 1e-6 else 0.0


def similarity_2pt(p1, p2, q1, q2):
    """Closed-form similarity (scale+rotation+translation) 2x3 matrix mapping
    src points p1,p2 onto dst q1,q2. Deterministic — no RANSAC surprises."""
    p1, p2, q1, q2 = map(lambda v: np.asarray(v, np.float64), (p1, p2, q1, q2))
    dp, dq = p2 - p1, q2 - q1
    np_ = np.linalg.norm(dp)
    if np_ < 1e-6:
        return None
    s = np.linalg.norm(dq) / np_
    ang = math.atan2(dq[1], dq[0]) - math.atan2(dp[1], dp[0])
    cos, sin = s * math.cos(ang), s * math.sin(ang)
    R = np.array([[cos, -sin], [sin, cos]], np.float64)
    t = q1 - R @ p1
    return np.array([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]]], np.float64)


def aligned_crops(frame, face):
    """Warp the frame into the canonical eye-aligned face frame, then return
    (mouth_gray_64, face_gray) crops — or (None, None) if alignment fails."""
    M = similarity_2pt(face[R_EYE].mean(0), face[L_EYE].mean(0), RE_DST, LE_DST)
    if M is None:
        return None, None
    aligned = cv2.warpAffine(frame, M, (CANON, CANON), flags=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    mx0, my0, mx1, my1 = (int(v * CANON) for v in MOUTH_BOX)
    mouth = cv2.resize(gray[my0:my1, mx0:mx1], (64, 64), interpolation=cv2.INTER_LINEAR)
    fx0, fy0, fx1, fy1 = (int(v * CANON) for v in FACE_BOX)
    return mouth, gray[fy0:fy1, fx0:fx1]


def box_crops(frame, box):
    """Detector-free fallback crops from a Haar face box."""
    x, y, w, h = box
    h_img, w_img = frame.shape[:2]

    def _sub(cx, cy, half_w, half_h, out):
        x0 = max(0, int(cx - half_w)); x1 = min(w_img, int(cx + half_w))
        y0 = max(0, int(cy - half_h)); y1 = min(h_img, int(cy + half_h))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        g = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, out, interpolation=cv2.INTER_LINEAR)

    mouth = _sub(x + w / 2, y + h * 0.78, w * 0.30, h * 0.20, (64, 64))
    face = _sub(x + w / 2, y + h / 2, w * 0.6, h * 0.6, (256, 256))
    return mouth, face


# --------------------------------------------------------------------------- #
# Single streaming pass: read -> detect -> derive (frames never accumulated)
# --------------------------------------------------------------------------- #
def process_video(path: Path, detect, kind, stride: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps_assumed = (not raw_fps) or (not math.isfinite(raw_fps)) or raw_fps <= 0
    fps = (25.0 if fps_assumed else raw_fps) / stride
    is_landmark = kind != "haar-box"

    mouth_crops, face_crops = [], []
    centroids, iods, cent_idx = [], [], []     # detected frames only, with index
    ear_series, mouth_open = [], []            # per kept frame (nan if no face)
    kept = faces_found = 0
    w = h = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride != 0:
            i += 1
            continue
        if w is None:
            h, w = frame.shape[:2]
        det = detect(frame)
        if det is None:
            ear_series.append(np.nan); mouth_open.append(np.nan)
            kept += 1; i += 1
            continue
        faces_found += 1

        if is_landmark:
            face = det
            iods.append(max(inter_ocular(face), 1.0))
            centroids.append(face[STABLE].mean(0)); cent_idx.append(kept)
            ear = 0.5 * (eye_aspect_ratio(face[R_EYE]) + eye_aspect_ratio(face[L_EYE]))
            ear_series.append(ear)
            mw = max(np.linalg.norm(face[MOUTH_CORNER_R] - face[MOUTH_CORNER_L]), 1.0)
            mouth_open.append(float(np.linalg.norm(
                face[MOUTH_INNER_TOP] - face[MOUTH_INNER_BOT]) / mw))
            mc, fc = aligned_crops(frame, face)
        else:
            box = det
            iods.append(max(box[2] * 0.45, 1.0))     # eye spacing ~ 0.45*face width
            centroids.append(np.array([box[0] + box[2] / 2, box[1] + box[3] / 2],
                                      np.float32)); cent_idx.append(kept)
            ear_series.append(np.nan); mouth_open.append(np.nan)
            mc, fc = box_crops(frame, box)

        if mc is not None:
            mouth_crops.append(mc)
        if fc is not None:
            face_crops.append(fc)
        kept += 1; i += 1
    cap.release()
    if kept == 0:
        raise SystemExit(f"no frames decoded: {path}")

    return dict(fps=fps, fps_assumed=fps_assumed, w=w, h=h, kept=kept,
                faces_found=faces_found, is_landmark=is_landmark,
                mouth_crops=mouth_crops, face_crops=face_crops,
                centroids=centroids, iods=iods, cent_idx=cent_idx,
                ear_series=ear_series, mouth_open=mouth_open)


# --------------------------------------------------------------------------- #
# Metric reduction
# --------------------------------------------------------------------------- #
def compute_metrics(d, notes):
    n = d["kept"]; fps = d["fps"]

    # mouth motion: per-pixel temporal std over canonical mouth crops.
    mc = d["mouth_crops"]
    mouth_motion = (float(np.mean(np.std(np.stack(mc).astype(np.float32), 0)))
                    if len(mc) >= 2 else None)
    if mc and len(mc) < d["faces_found"]:
        notes.append(f"mouth_crops {len(mc)}/{d['faces_found']} survived (edge clipping)")

    # head motion: drift only between temporally ADJACENT detected frames.
    head_motion = None
    c = d["centroids"]
    if len(c) >= 2:
        c = np.stack(c); idx = np.array(d["cent_idx"]); iod = np.array(d["iods"])
        steps = [float(np.linalg.norm(c[k] - c[k - 1]) / iod[k])
                 for k in range(1, len(c)) if idx[k] - idx[k - 1] == 1]
        if steps:
            head_motion = float(np.mean(steps))
        else:
            head_motion = 0.0
            notes.append("head_motion: no temporally-adjacent detected frames "
                         "(detection gaps) — reported 0.0, not a true measurement")

    # face sharpness: variance of Laplacian on the canonical face crop.
    fc = d["face_crops"]
    face_sharpness = (float(np.mean([cv2.Laplacian(f, cv2.CV_64F).var() for f in fc]))
                      if fc else None)
    if fc and len(fc) < d["faces_found"]:
        notes.append(f"face_crops {len(fc)}/{d['faces_found']} survived (edge clipping)")

    # blinks: EAR dips below a per-clip baseline; rate over face-present time only.
    blink_count = blinks_per_min = ear_mean = None
    if d["is_landmark"]:
        ear = np.array(d["ear_series"], np.float32)
        valid = ear[~np.isnan(ear)]
        if valid.size >= int(fps):
            ear_mean = float(np.median(valid))
            # Anchor the threshold to the OPEN-eye state (high percentile) so the
            # blink count doesn't depend on how many blinks already lowered the
            # mean — keeps blink_count comparable across rounds.
            open_ref = float(np.percentile(valid, 80))
            lo, hi = open_ref * EAR_BLINK_FRAC, open_ref * EAR_REOPEN_FRAC
            count, closed = 0, False
            for v in ear:
                if np.isnan(v):
                    continue
                if not closed and v < lo:
                    closed = True; count += 1
                elif closed and v > hi:
                    closed = False
            blink_count = int(count)
            present_min = (valid.size / fps) / 60.0
            blinks_per_min = round(blink_count / present_min, 2) if present_min > 0 else None

    if head_motion is not None and head_motion > HEAD_MOTION_CAVEAT:
        notes.append("mouth_motion may include residual out-of-plane head-pose "
                     f"energy (head_motion={round(head_motion, 5)})")

    return {
        "mouth_motion": _round(mouth_motion),
        "head_motion": _round(head_motion, 5),
        "face_sharpness": _round(face_sharpness, 2),
        "blink_count": blink_count,
        "blinks_per_min": blinks_per_min,
        "ear_mean": _round(ear_mean, 4),
    }


def compute_sync(video_path: Path, mouth_open, stride, notes):
    """Cross-correlate audio energy vs mouth opening; return (lag_ms, corr, note).
    SIGN: positive lag = mouth leads audio (lips early); negative = lips late.
    The frame cadence is recovered from the audio length (n frames span the whole
    track), so sync is correct even when the container's fps is unreadable/wrong."""
    if stride > 1:
        return None, None, "sync skipped (stride>1 corrupts the audio↔frame grid)"
    mo = np.array(mouth_open, dtype=np.float32)
    if np.isnan(mo).all():
        return None, None, "no mouth landmarks for sync"
    wav = _extract_audio(video_path)
    if wav is None:
        return None, None, "no audio track"
    sig, sr = wav
    n = len(mo)
    if n == 0 or len(sig) == 0:
        return None, None, "empty signal for sync"
    eff_fps = n * sr / len(sig)               # cadence from audio, not container fps
    hop = len(sig) / n                        # audio samples per video frame
    env = np.empty(n, np.float32)
    for i in range(n):
        seg = sig[int(i * hop):min(len(sig), int((i + 1) * hop))]
        env[i] = float(np.sqrt(np.mean(seg ** 2) + 1e-9)) if seg.size else 0.0

    a = _fill_nan(mo)
    b = env
    max_lag = int(round(0.3 * eff_fps))      # search +/-300 ms
    best_lag, best_corr, evaluated = 0, -2.0, False
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            x, y = a[-lag:], b[:lag]
        elif lag > 0:
            x, y = a[:len(a) - lag], b[lag:]
        else:
            x, y = a, b
        m = min(len(x), len(y))
        if m < eff_fps:
            continue
        xs, ys = x[:m], y[:m]
        sx, sy = xs.std(), ys.std()
        if sx < 1e-6 or sy < 1e-6:
            continue
        c = float(np.mean((xs - xs.mean()) * (ys - ys.mean())) / (sx * sy))   # Pearson
        evaluated = True
        if c > best_corr:
            best_corr, best_lag = c, lag
    if not evaluated:
        return None, None, "clip too short for sync cross-correlation"
    return round(best_lag / eff_fps * 1000.0, 1), round(best_corr, 3), None


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def _round(x, nd=4):
    return round(x, nd) if isinstance(x, (int, float)) and x is not None else x


def _fill_nan(v):
    v = v.copy()
    if np.isnan(v).all():
        return v
    idx = np.arange(len(v))
    good = ~np.isnan(v)
    v[~good] = np.interp(idx[~good], idx[good], v[good])
    return v


def _extract_audio(video_path: Path, sr: int = 16000):
    import soundfile as sf
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1",
             "-ar", str(sr), "-f", "wav", out],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode != 0 or os.path.getsize(out) == 0:
            return None
        sig, got_sr = sf.read(out, dtype="float32")
        if sig.ndim > 1:
            sig = sig.mean(1)
        if sig.size == 0:
            return None
        return sig, got_sr
    except FileNotFoundError:
        return None       # ffmpeg not installed
    finally:
        Path(out).unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Avatar realism metrics from an mp4.")
    ap.add_argument("video", type=Path)
    ap.add_argument("--label", default="", help="tag for the one-line record")
    ap.add_argument("--json", type=Path, help="write full metrics JSON here")
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cpu"),
                    choices=["cuda", "cpu"],
                    help="DWPose device; default cpu so eval never steals VRAM")
    ap.add_argument("--musetalk-dir", type=Path,
                    default=Path(os.environ.get("MUSETALK_DIR", "/opt/MuseTalk")))
    ap.add_argument("--stride", type=int, default=1,
                    help="sample every Nth frame (blink+sync need stride=1)")
    args = ap.parse_args()
    stride = max(1, args.stride)

    detect, kind = load_detector(args.musetalk_dir, args.device)
    d = process_video(args.video, detect, kind, stride)

    notes = []
    if kind == "haar-box":
        notes.append("DETECTOR=haar-box: coarse box geometry — NOT comparable to "
                     "dwpose-onnx rounds; blink/sync unavailable")
    if d["fps_assumed"]:
        notes.append("fps unreadable from container; assumed 25 — fps-derived "
                     "metrics (blinks_per_min, sync_offset_ms, duration) approximate")
    if stride > 1:
        notes.append("stride>1: blink_count uses decimated frames (less reliable)")

    metrics = compute_metrics(d, notes)
    lag_ms, corr, sync_note = compute_sync(
        args.video, d["mouth_open"], stride, notes)
    if sync_note:
        notes.append(sync_note)

    rec = {
        "label": args.label or args.video.stem,
        "file": args.video.name,
        "detector": kind,
        "duration_sec": round(d["kept"] / d["fps"], 2),
        "fps": round(d["fps"], 2),
        "frame_count": d["kept"],
        "stride": stride,
        "width": d["w"], "height": d["h"],
        "face_detection_rate": round(d["faces_found"] / d["kept"], 3),
        **metrics,
        "sync_offset_ms": lag_ms,
        "sync_corr": corr,
        "notes": notes,
    }

    line = (f"[{rec['label']}] {rec['file']} {rec['width']}x{rec['height']} "
            f"{rec['duration_sec']}s mouth={rec['mouth_motion']} "
            f"head={rec['head_motion']} blink={rec['blink_count']} "
            f"({rec['blinks_per_min']}/min) sharp={rec['face_sharpness']} "
            f"sync={rec['sync_offset_ms']}ms (r={rec['sync_corr']}) "
            f"faces={int(rec['face_detection_rate'] * 100)}% [{rec['detector']}]")
    print(line)
    if args.json:
        args.json.write_text(json.dumps(rec, indent=2))
        print(f"-> {args.json}")
    else:
        print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
