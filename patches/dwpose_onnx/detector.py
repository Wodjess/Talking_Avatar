"""ONNX DWPose detector for MuseTalk (drop-in replacement for mmpose).

MuseTalk's stock ``preprocessing.py`` pulls face landmarks from mmpose+mmcv,
which has no prebuilt wheel for CUDA 12.8 / torch 2.7+ and is painful to build
from source on Blackwell (sm_120). DWPose ships the *same* RTMPose model as
ONNX, runnable via onnxruntime-gpu with zero compilation.

This wrapper returns the RAW COCO-WholeBody 133-keypoint array — it deliberately
does NOT apply the OpenPose neck-insertion/reordering that DWPose's own
``wholebody.py`` does, because that would shift indices and break MuseTalk's
``keypoints[0][23:91]`` face slice.
"""
from __future__ import annotations

import logging

import numpy as np
import onnxruntime as ort

from .onnxdet import inference_detector
from .onnxpose import inference_pose

log = logging.getLogger("dwpose_onnx")


class DWposeDetector:
    def __init__(self, det_path: str, pose_path: str, device: str = "cuda"):
        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session_det = ort.InferenceSession(det_path, providers=providers)
        self.session_pose = ort.InferenceSession(pose_path, providers=providers)
        # Surface a silent CPU fallback: onnxruntime quietly drops to CPU if the
        # CUDA EP can't init (e.g. onnxruntime-gpu vs CUDA 12.8 mismatch), which
        # looks like "MuseTalk is just slow" rather than "GPU pose is broken".
        if device == "cuda":
            for name, sess in (("det", self.session_det), ("pose", self.session_pose)):
                if "CUDAExecutionProvider" not in sess.get_providers():
                    log.warning(
                        "DWPose ONNX (%s) is running on CPU — CUDAExecutionProvider "
                        "did not bind (check onnxruntime-gpu vs CUDA 12.8). Pose will be slow.",
                        name,
                    )

    def __call__(self, ori_img: np.ndarray):
        """Return (keypoints[N,133,2], scores[N,133]) in COCO-WholeBody order."""
        det = inference_detector(self.session_det, ori_img)
        keypoints, scores = inference_pose(self.session_pose, det, ori_img)
        return keypoints, scores
