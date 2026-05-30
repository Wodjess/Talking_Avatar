"""LivePortrait driver (R1): animate a still portrait with a driving clip.

We shell out to LivePortrait's stock ``inference.py`` (its tested path) rather
than importing its internals — same rationale as the MuseTalk engine. Only the
*human* portrait pipeline is used (pure torch + ONNX); the animal/X-Pose path
with its custom CUDA op is never invoked, so there's nothing to compile.

The face-detect/landmark ONNX stage is forced onto CPU: onnxruntime-gpu <= 1.24
ships no sm_120 (Blackwell) kernels. Those models are tiny and run once per
portrait, so the cost is trivial; the heavy warping/generator stays on the GPU.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from ..config import settings
from ..logging_conf import get_logger

log = get_logger(__name__)

GENERATION_TIMEOUT_SEC = 600
# A real driving clip is megabytes; an unfetched LFS pointer / empty file is
# tiny. Reject below this so we short-circuit instead of spawning a doomed run.
MIN_DRIVING_BYTES = 100_000


class LivePortraitDriver:
    def __init__(self) -> None:
        self.repo = Path(settings.liveportrait_repo_dir)
        self.inference = self.repo / "inference.py"
        self.weights = self.repo / "pretrained_weights"
        self.driving = Path(settings.idle_driving_template)
        # A representative subset of the human-pipeline weights (see
        # scripts/download_liveportrait.sh for the full layout).
        self._required_weights = [
            self.weights / "liveportrait" / "base_models" / "appearance_feature_extractor.pth",
            self.weights / "liveportrait" / "base_models" / "warping_module.pth",
            self.weights / "liveportrait" / "base_models" / "spade_generator.pth",
            self.weights / "liveportrait" / "base_models" / "motion_extractor.pth",
            self.weights / "insightface" / "models" / "buffalo_l" / "det_10g.onnx",
        ]

    def available(self) -> bool:
        if not self.inference.exists():
            log.warning("LivePortrait: inference.py missing at %s", self.inference)
            return False
        if not self.driving.exists() or self.driving.stat().st_size < MIN_DRIVING_BYTES:
            log.warning("LivePortrait: driving template missing/not real media at %s", self.driving)
            return False
        missing = [str(p) for p in self._required_weights if not p.exists()]
        if missing:
            log.warning("LivePortrait: weights missing:\n  %s", "\n  ".join(missing))
            return False
        return True

    def animate(self, *, source_image: Path, out_path: Path, job_id: str | None = None) -> None:
        """Render a short idle loop from ``source_image`` into ``out_path``."""
        jlog = get_logger(__name__, job_id)
        source_image = Path(source_image)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Render into a private per-call scratch dir, NOT the shared idle cache.
        # LivePortrait names outputs by the source-file stem and also drops a
        # side-by-side ``*_concat.mp4``; isolating the run means the output glob
        # can only match THIS run's clip (no cross-portrait stem collision, no
        # adoption of a stale orphan from a killed prior run) and the scratch —
        # including the _concat artifact — is wiped afterwards. Mirrors the
        # per-job workdir + rmtree pattern in MuseTalkEngine.generate.
        scratch = Path(tempfile.mkdtemp(prefix="lp_", dir=str(out_path.parent)))
        try:
            cmd = [
                "python", str(self.inference),
                "-s", str(source_image.resolve()),
                "-d", str(self.driving.resolve()),
                "-o", str(scratch.resolve()),
                "--driving_multiplier", str(settings.idle_driving_multiplier),
            ]
            # Relative motion + stitching + pasteback are LivePortrait defaults
            # and keep the source identity/framing, so we don't override them.
            # We do NOT pass --flag_force_cpu: it would force torch to the CPU
            # too (minutes/clip). torch stays on GPU; the ONNX face stage uses
            # onnxruntime's own CPU fallback on sm_120.

            jlog.info("liveportrait: animating %s (mult=%s)", source_image.name, settings.idle_driving_multiplier)
            proc = subprocess.run(
                cmd, cwd=str(self.repo),
                capture_output=True, text=True, timeout=GENERATION_TIMEOUT_SEC,
            )

            produced = self._locate_output(scratch, source_image)
            if produced is None:
                tail = f"{proc.stdout or ''}\n{proc.stderr or ''}"[-1500:]
                raise RuntimeError(
                    f"LivePortrait produced no animation (rc={proc.returncode}).\n--- log tail ---\n{tail}"
                )
            produced.replace(out_path)
            jlog.info("liveportrait: wrote idle loop %s", out_path.name)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    @staticmethod
    def _locate_output(scratch: Path, source_image: Path) -> Path | None:
        """LivePortrait writes ``<src_stem>--<driving_stem>.mp4`` (plus a
        side-by-side ``*_concat.mp4``) into the output dir. The scratch holds
        exactly one run, so return its single clean (non-_concat) clip."""
        candidates = [
            p for p in scratch.glob(f"{source_image.stem}--*.mp4")
            if not p.name.endswith("_concat.mp4") and p.stat().st_size > 0
        ]
        return candidates[0] if candidates else None
