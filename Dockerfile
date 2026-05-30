# MuseTalk + Silero worker/API image for NVIDIA RTX 5090 (Blackwell, sm_120).
# sm_120 REQUIRES torch built against CUDA 12.8 (cu128); older builds won't run.
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

# System deps: python, ffmpeg (muxing), libGL/glib (opencv), git/curl (clone+weights).
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3-pip python3.10-dev \
        ffmpeg git curl ca-certificates \
        libgl1 libglib2.0-0 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel

# 1) Torch for sm_120 — cu128 wheels. Pin a known-good, field-tested set.
ARG TORCH_VERSION=2.7.1
ARG TORCHVISION_VERSION=0.22.1
ARG TORCHAUDIO_VERSION=2.7.1
RUN pip install \
        torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} torchaudio==${TORCHAUDIO_VERSION} \
        --index-url https://download.pytorch.org/whl/cu128

# 2) App + ML deps.
COPY requirements.txt requirements-ml.txt /tmp/
RUN pip install -r /tmp/requirements.txt -r /tmp/requirements-ml.txt

# Fail the BUILD (not job #1) if the transformers/hub/diffusers pins are an
# incompatible combo — these are imported at MuseTalk inference startup.
RUN python -c "from transformers import WhisperModel, AutoFeatureExtractor; from diffusers import AutoencoderKL, UNet2DConditionModel; print('hf import smoke ok')"

# 3) Clone MuseTalk at a pinned commit and overlay our ONNX-DWPose patch.
ARG MUSETALK_COMMIT=0a89dec45a0192b824e3cf4daf96c239440c5ed8
RUN git clone https://github.com/TMElyralab/MuseTalk.git /opt/MuseTalk \
    && cd /opt/MuseTalk && git checkout ${MUSETALK_COMMIT}

COPY patches/preprocessing.py /opt/MuseTalk/musetalk/utils/preprocessing.py
COPY patches/dwpose_onnx/ /opt/MuseTalk/musetalk/utils/dwpose_onnx/
COPY patches/run_inference.py /opt/MuseTalk/run_inference.py

# Pre-fetch S3FD (small) into the repo so it never downloads at runtime.
RUN curl -fsSL https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth \
        -o /opt/MuseTalk/musetalk/utils/face_detection/detection/sfd/s3fd.pth

# 4) Bake Silero TTS for offline-deterministic load: clone the repo locally
#    (so torch.hub uses source='local', no GitHub round-trip at runtime) and
#    warm the model .pt cache. No `|| true`: a failed warm fails the build.
RUN git clone --depth 1 https://github.com/snakers4/silero-models /opt/silero-models
RUN python -c "import torch; \
[torch.hub.load(repo_or_dir='/opt/silero-models', source='local', model='silero_tts', language=l, speaker=s, trust_repo=True) \
 for l,s in [('ru','v4_ru'),('en','v3_en')]]"

# 4b) LivePortrait (R1 idle-loop animation). HUMAN pipeline only — pure torch +
#     ONNX, no custom CUDA op (the animal/X-Pose build is never invoked). The
#     repo's example media (incl. the driving clip d0.mp4) are plain git blobs,
#     not LFS, so a depth-1 clone materializes them. Install its deps WITHOUT
#     disturbing the proven MuseTalk stack: concatenate its two requirement
#     files, drop the `-r` include line, and strip (a) every package we already
#     pin — torch family, numpy, onnxruntime*, transformers, diffusers,
#     accelerate, huggingface_hub, opencv-python — and (b) the demo/training
#     heavies the human inference path never imports — gradio, matplotlib, and
#     albumentations (which otherwise pulls opencv-python-headless and shadows
#     our pinned opencv 4.9). NOTE: the `onnx` package is intentionally KEPT —
#     LivePortrait's vendored InsightFace imports it at load time (it's separate
#     from onnxruntime and we don't pin it). Weights (~1 GB) are NOT baked — they
#     land in a volume at runtime via scripts/download_liveportrait.sh (gated on
#     AVATAR_MODE=video).
RUN git clone --depth 1 https://github.com/KwaiVGI/LivePortrait.git /opt/LivePortrait \
    && cd /opt/LivePortrait \
    && test "$(stat -c%s assets/examples/driving/d0.mp4)" -gt 100000 \
    && grep -hvE '^\s*-r\s' requirements_base.txt requirements.txt \
       | grep -viE '^(torch|torchvision|torchaudio|numpy|onnxruntime(-[a-z]+)?|transformers|diffusers|accelerate|huggingface[-_]hub|opencv-python|gradio|albumentations|matplotlib)([=<>!~ ]|$)' \
       > /tmp/lp-reqs.txt \
    && pip install -r /tmp/lp-reqs.txt

# Re-assert the proven stack AFTER LivePortrait's install: any accidental
# clobber of the MuseTalk-validated pins must fail the BUILD, not ship silently.
RUN python -c "import numpy, onnxruntime, transformers, cv2; \
from transformers import WhisperModel, AutoFeatureExtractor; \
from diffusers import AutoencoderKL, UNet2DConditionModel; \
assert numpy.__version__.startswith('1.'), 'numpy bumped to '+numpy.__version__; \
assert onnxruntime.__version__ == '1.20.1', 'onnxruntime bumped to '+onnxruntime.__version__; \
assert transformers.__version__ == '4.39.2', 'transformers bumped to '+transformers.__version__; \
assert cv2.__version__.startswith('4.9'), 'opencv bumped to '+cv2.__version__; \
print('post-LivePortrait stack ok')"

# 4c) GFPGAN face restoration (R2). pip-installed (no repo clone). basicsr's
#     unversioned numpy/opencv-python deps are already satisfied by our pins, so
#     pip won't upgrade them; the re-assert below fails the BUILD if anything
#     here clobbers the MuseTalk-validated stack anyway. basicsr does
#     `from torchvision.transforms.functional_tensor import ...` (removed in
#     torchvision >= 0.17) — our app/pipeline/upscale.py installs a sys.modules
#     shim before importing gfpgan, so no source patch is needed (the smoke
#     below mirrors that shim to prove the import path works at build time).
#     tb-nightly is pinned: gfpgan drags it in unpinned and it's a rolling index
#     (never imported on the restore path) — pinning keeps the build reproducible.
RUN pip install basicsr==1.4.2 facexlib==0.3.0 gfpgan==1.3.8 tb-nightly==2.9.0a20220501

# Bake the small facexlib face-detect (~110MB) + parsing (~85MB) weights so they
# never download at runtime. GFPGANer hardcodes FaceRestoreHelper(model_rootpath=
# 'gfpgan/weights') — a CWD-relative literal — and facexlib's load_file_from_url
# resolves it via os.path.abspath against the worker CWD (= WORKDIR /app; the
# entrypoint never cd's), so the det/parse weights must live at /app/gfpgan/weights.
# (NOTE the parsing weight ships on the v0.2.2 facexlib release tag, NOT v0.1.0 —
# v0.1.0 has no parsing_parsenet.pth and 404s.) The big GFPGANv1.4.pth weight is
# fetched into a separate volume at runtime, gated on UPSCALE.
RUN mkdir -p /app/gfpgan/weights \
    && curl -fsSL https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth \
         -o /app/gfpgan/weights/detection_Resnet50_Final.pth \
    && curl -fsSL https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth \
         -o /app/gfpgan/weights/parsing_parsenet.pth

# Smoke the gfpgan import (with the runtime shim), confirm the baked weights are
# where GFPGANer will read them, AND re-assert the pinned stack: a clobber or a
# missing weight must fail the BUILD, not ship silently or die on job #1.
RUN python -c "import sys, os, torchvision.transforms.functional as F; \
sys.modules['torchvision.transforms.functional_tensor'] = F; \
from gfpgan import GFPGANer; \
from facexlib.utils.face_restoration_helper import FaceRestoreHelper; \
import numpy, onnxruntime, transformers, cv2; \
assert os.path.getsize('/app/gfpgan/weights/detection_Resnet50_Final.pth') > 100000000, 'detection weight too small'; \
assert os.path.getsize('/app/gfpgan/weights/parsing_parsenet.pth') > 50000000, 'parsing weight too small'; \
assert numpy.__version__.startswith('1.'), 'numpy bumped to '+numpy.__version__; \
assert onnxruntime.__version__ == '1.20.1', 'onnxruntime bumped to '+onnxruntime.__version__; \
assert transformers.__version__ == '4.39.2', 'transformers bumped to '+transformers.__version__; \
assert cv2.__version__.startswith('4.9'), 'opencv bumped to '+cv2.__version__; \
print('post-GFPGAN stack ok')"

# 4d) Coqui XTTS v2 expressive/cloned voice (R3) in an ISOLATED venv. coqui-tts
#     drags a NEWER transformers (and friends) than the MuseTalk-validated pins;
#     installing it into the system env would clobber them. So we build a venv
#     with --system-site-packages: it SHARES the cu128 torch/torchaudio already
#     installed (no second multi-GB torch download — pip sees them as satisfied),
#     while coqui-tts's unique deps land in the venv and shadow the system copies
#     for the venv interpreter ONLY. The worker process never imports coqui-tts;
#     it shells out to /opt/xtts-venv/bin/python (scripts/xtts_infer.py), exactly
#     like the MuseTalk subprocess. The ~1.8GB XTTS checkpoint is fetched into a
#     volume at runtime, gated on TTS_ENGINE=xtts. COQUI_TTS_VERSION is an ARG so
#     a compat bump can be tried without editing the Dockerfile.
# NOTE: coqui-tts's deps are unpinned floors (transformers>=4.43, spacy, gruut,
# numpy<2, ...) so this top-level pin is NOT a full lock — the venv freeze is
# captured into requirements-xtts.lock after the first green build (then this
# RUN switches to --no-deps against it). Two explicit guards are load-bearing:
#   * `numpy<2` (coqui's own bound, restated) so pip FAILS the build rather than
#     shadowing a numpy 2.x into the venv that would ABI-break the SHARED torch.
#   * `transformers>=4.43,<4.48` — coqui-tts 0.24.3 floors >=4.43 with NO ceiling,
#     so an unconstrained install pulls a too-new transformers that REMOVED
#     `LogitsWarper` (gone in 4.48), which TTS.tts.models.xtts imports → ImportError.
#     Cap below 4.48 (still satisfies the floor); pip picks the newest 4.47.x.
# python3.10-venv (ensurepip) isn't in the base image's python3.10 + python3-pip
# — install it here (a layer AFTER GFPGAN) so the venv can bootstrap without
# busting the cached torch/MuseTalk/LivePortrait/GFPGAN layers above.
ARG COQUI_TTS_VERSION=0.24.3
RUN apt-get update && apt-get install -y --no-install-recommends python3.10-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv --system-site-packages /opt/xtts-venv \
    && /opt/xtts-venv/bin/pip install --no-cache-dir \
        "coqui-tts==${COQUI_TTS_VERSION}" "numpy<2" "transformers>=4.43,<4.48"

# Smoke (a) the venv imports TTS + XTTS, (b) it SHARES the system cu128 torch
# (not a venv-local reinstall) and keeps numpy 1.x — the exact ABI-clobber modes
# the system re-assert below can't see — AND (c) the SYSTEM interpreter's
# MuseTalk pins are still intact (the venv install didn't leak into system
# site-packages). Any failure must fail the BUILD, not ship broken / die on job #1.
RUN /opt/xtts-venv/bin/python -c "import torch, numpy; from TTS.tts.models.xtts import Xtts; from TTS.tts.configs.xtts_config import XttsConfig; \
assert torch.version.cuda and torch.version.cuda.startswith('12.8'), 'xtts venv torch not cu128: '+str(torch.version.cuda); \
assert numpy.__version__.startswith('1.'), 'xtts venv numpy bumped to '+numpy.__version__; \
assert not torch.__file__.startswith('/opt/xtts-venv'), 'xtts venv pulled its OWN torch (not shared): '+torch.__file__; \
print('xtts venv import ok (torch', torch.__version__, 'shared, numpy', numpy.__version__ + ')')"
RUN python -c "import numpy, onnxruntime, transformers, cv2; \
from transformers import WhisperModel, AutoFeatureExtractor; \
from diffusers import AutoencoderKL, UNet2DConditionModel; \
assert numpy.__version__.startswith('1.'), 'numpy bumped to '+numpy.__version__; \
assert onnxruntime.__version__ == '1.20.1', 'onnxruntime bumped to '+onnxruntime.__version__; \
assert transformers.__version__ == '4.39.2', 'transformers bumped to '+transformers.__version__; \
assert cv2.__version__.startswith('4.9'), 'opencv bumped to '+cv2.__version__; \
print('post-XTTS system stack ok')"

# 4e) SadTalker full-head animation (R4) in an ISOLATED venv, same rationale as
#     XTTS: SadTalker pins a 2023 dep set (face-alignment 1.3.5, librosa 0.9.2,
#     kornia 0.6.8, scikit-image 0.19.3) that would clobber the MuseTalk-validated
#     stack if installed system-wide. The venv is --system-site-packages so it
#     SHARES the cu128 torch family AND the basicsr/facexlib/gfpgan already
#     installed for GFPGAN (R2) — pip sees those satisfied and won't reinstall —
#     while SadTalker's unique deps land venv-local. The worker never imports
#     SadTalker; it shells out to /opt/sadtalker-venv/bin/python via
#     scripts/sadtalker_infer.py (a runpy launcher that monkeypatches torch.load's
#     weights_only default and shims basicsr's removed functional_tensor, so we
#     touch ZERO SadTalker source). SadTalker compiles no custom CUDA op (pure
#     PyTorch — verified), so sm_120 is fine. Checkpoints (~1 GB safetensors +
#     mappings) are fetched into a volume at runtime, gated on LIPSYNC_ENGINE.
# Filter the upstream requirements: drop torch/torchvision/torchaudio (shared),
# numpy (system 1.26.4 must win — their numpy==1.23.4 would shadow a stale numpy
# under the shared torch), and gradio (demo UI, never used via subprocess). The
# `numpy<2` guard makes pip FAIL the build rather than ever shadow a numpy 2.x
# into the venv that would ABI-break the shared torch.
# Pin the volatile transitive deps explicitly: numba/llvmlite drives the
# librosa/resampy stack and a future floor-only resolution could drop py3.10 or
# shift the numpy C-API ABI range, breaking the build with zero source change.
# numba 0.59.1 = last broad numpy<2 + py3.10 line; satisfies librosa 0.9.2 +
# resampy 0.3.1 + scipy 1.10.1. (Other unpinned reqs — av/tqdm/pyyaml/gfpgan/
# safetensors — are low-risk; a requirements-sadtalker.lock can be captured
# from the first green build as a future hardening step.)
# numpy<1.24: SadTalker (2023) uses numpy 1.24+ -removed/tightened APIs (bare
# `np.float`, lenient `np.array` of mixed scalars+sequences). Forcing a venv-
# LOCAL numpy in the [1.22,1.24) range satisfies SadTalker without touching its
# source; the shared cu128 torch's numpy-1.x ABI compatibility is preserved. The
# SYSTEM numpy stays 1.26.4 for the MuseTalk/XTTS/GFPGAN pins (the post-stack
# re-assert below catches a leak).
ARG SADTALKER_COMMIT=cd4c0465ae0b54a6f85af57f5c65fec9fe23e7f8
RUN git clone https://github.com/OpenTalker/SadTalker.git /opt/SadTalker \
    && cd /opt/SadTalker && git checkout ${SADTALKER_COMMIT} \
    && python -m venv --system-site-packages /opt/sadtalker-venv \
    && grep -ivE '^\s*(torch|torchvision|torchaudio|numpy|gradio)([=<>!~ ]|$)' requirements.txt \
       > /tmp/sadtalker-reqs.txt \
    && /opt/sadtalker-venv/bin/pip install --no-cache-dir -r /tmp/sadtalker-reqs.txt \
        "numpy>=1.22,<1.24" "numba==0.59.1"

# Bake facexlib's retinaface_resnet50 + awing_fan weights into facexlib's own
# default cache by running its init_* functions at build time — SadTalker's
# crop/landmark step calls those at inference, and without this they'd be
# fetched at first-job runtime on the shared prod GPU (facexlib.load_file_from_url
# uses torch.hub, which HF_HUB_OFFLINE does NOT gate). Built on CPU. Three shims
# are installed BEFORE the facexlib import:
#   * functional_tensor (basicsr transitive — mirrors upscale.py / the launcher).
#   * torch.load weights_only=False (torch>=2.6 default rejects pickled state).
#   * torch.load map_location='cpu' (downloaded .pth files carry CUDA storage
#     tags; the build host has no GPU, so deserialization on the default
#     location fails).
# This makes the SadTalker face-detector path TRULY offline at runtime.
RUN /opt/sadtalker-venv/bin/python -c "import sys, torch, torchvision.transforms.functional as F; \
sys.modules['torchvision.transforms.functional_tensor']=F; \
_orig=torch.load; \
torch.load=lambda *a, **kw: _orig(*a, **{**{'weights_only':False,'map_location':'cpu'}, **kw}); \
from facexlib.detection import init_detection_model; \
from facexlib.alignment import init_alignment_model; \
init_detection_model('retinaface_resnet50', half=False, device='cpu'); \
init_alignment_model('awing_fan', device='cpu'); \
print('facexlib retinaface+awing weights baked for SadTalker (offline at runtime)')"

# Smoke (a) the venv imports SadTalker's critical new deps, (b) it SHARES the
# system cu128 torch (not a venv-local reinstall) and keeps numpy 1.x, (c) the
# R2-installed basicsr/facexlib/gfpgan are reused from system site-packages (the
# central --system-site-packages design claim — without this assertion a future
# filter/pin change that pulled venv-local copies would diverge from R2 silently),
# AND (d) the SYSTEM interpreter's MuseTalk pins are still intact (the venv
# install didn't leak). Any failure fails the BUILD, not job #1. The
# functional_tensor shim is required to import gfpgan (its basicsr import).
RUN /opt/sadtalker-venv/bin/python -c "import sys, torchvision.transforms.functional as F; \
sys.modules['torchvision.transforms.functional_tensor']=F; \
import torch, numpy, safetensors, librosa, kornia, facexlib, gfpgan; \
assert torch.version.cuda and torch.version.cuda.startswith('12.8'), 'sadtalker venv torch not cu128: '+str(torch.version.cuda); \
assert numpy.__version__.startswith('1.23'), 'sadtalker venv numpy is not the pinned 1.23.x: '+numpy.__version__; \
assert numpy.__file__.startswith('/opt/sadtalker-venv'), 'sadtalker venv numpy is NOT venv-local (system 1.26.x would leak SadTalker breaks): '+numpy.__file__; \
assert not torch.__file__.startswith('/opt/sadtalker-venv'), 'sadtalker venv pulled its OWN torch (not shared): '+torch.__file__; \
assert not facexlib.__file__.startswith('/opt/sadtalker-venv'), 'sadtalker venv reinstalled facexlib (R2 not shared): '+facexlib.__file__; \
assert not gfpgan.__file__.startswith('/opt/sadtalker-venv'), 'sadtalker venv reinstalled gfpgan (R2 not shared): '+gfpgan.__file__; \
print('sadtalker venv import ok (torch', torch.__version__, 'shared, numpy', numpy.__version__, 'venv-local, facexlib+gfpgan shared from R2)')"
RUN python -c "import numpy, onnxruntime, transformers, cv2; \
from transformers import WhisperModel, AutoFeatureExtractor; \
from diffusers import AutoencoderKL, UNet2DConditionModel; \
assert numpy.__version__.startswith('1.'), 'numpy bumped to '+numpy.__version__; \
assert onnxruntime.__version__ == '1.20.1', 'onnxruntime bumped to '+onnxruntime.__version__; \
assert transformers.__version__ == '4.39.2', 'transformers bumped to '+transformers.__version__; \
assert cv2.__version__.startswith('4.9'), 'opencv bumped to '+cv2.__version__; \
print('post-SadTalker system stack ok')"

# 4f) R7-gaze: mediapipe FaceMesh in an ISOLATED venv. mediapipe pins protobuf
#     (a narrow band incompatible with the system grpcio/celery transitive deps)
#     and numpy<2 — both would clobber the worker's runtime if installed
#     system-wide. The venv is --system-site-packages so it SHARES the cu128
#     torch/numpy 1.x family already in the image (mediapipe runs CPU-only;
#     torch isn't imported, but sharing keeps the install footprint at
#     ~50 MB rather than a fresh torch). Driven by scripts/gaze_infer.py via
#     subprocess from app/pipeline/gaze.py (R3/R4/R6 pattern).
ARG MEDIAPIPE_VERSION=0.10.18
RUN python -m venv --system-site-packages /opt/gaze-venv \
    && /opt/gaze-venv/bin/pip install --no-cache-dir \
        "mediapipe==${MEDIAPIPE_VERSION}" "numpy<2"

# Smoke (a) mediapipe imports + FaceMesh constructs (catches a partial install
# / missing weights early), (b) the venv shares system torch + numpy 1.x,
# (c) the SYSTEM stack's numpy/transformers/cv2 pins are still intact (the
# mediapipe install didn't leak into system site-packages). Any failure fails
# the BUILD, not job #1.
RUN /opt/gaze-venv/bin/python -c "import mediapipe, numpy; \
fm = mediapipe.solutions.face_mesh.FaceMesh(refine_landmarks=True); fm.close(); \
assert numpy.__version__.startswith('1.'), 'gaze venv numpy bumped to '+numpy.__version__; \
print('gaze venv import ok (mediapipe', mediapipe.__version__ + ', numpy', numpy.__version__ + ')')"
RUN python -c "import numpy, onnxruntime, transformers, cv2; \
assert numpy.__version__.startswith('1.'), 'numpy bumped to '+numpy.__version__; \
assert onnxruntime.__version__ == '1.20.1', 'onnxruntime bumped to '+onnxruntime.__version__; \
assert transformers.__version__ == '4.39.2', 'transformers bumped to '+transformers.__version__; \
assert cv2.__version__.startswith('4.9'), 'opencv bumped to '+cv2.__version__; \
print('post-gaze system stack ok')"

# 5) App code + assets + entrypoints.
WORKDIR /app
COPY app/ /app/app/
COPY assets/ /app/assets/
COPY scripts/ /app/scripts/
COPY docker/ /app/docker/
RUN chmod +x /app/docker/*.sh /app/scripts/*.sh

# Seed built-in avatars from MuseTalk's demo portraits (known-good faces).
RUN mkdir -p /app/assets/avatars \
    && cp /opt/MuseTalk/assets/demo/man/man.png      /app/assets/avatars/default.png \
    && cp /opt/MuseTalk/assets/demo/monalisa/monalisa.png /app/assets/avatars/monalisa.png \
    && cp /opt/MuseTalk/assets/demo/sun1/sun.png     /app/assets/avatars/sun.png

# R6.a: bake the SadTalker --ref_eyeblink reference clip into the image at
# /app/assets/blink_ref.mp4 (Apache-2.0 source from /opt/SadTalker/examples/
# ref_video). Living in the image layer is the WHOLE point — /app/assets/ is
# NOT a volume mount, so a runtime `docker compose exec ... ffmpeg ... > /app/
# assets/blink_ref.mp4` would be wiped by the next `--force-recreate` (O1).
# Operators OPT IN at deploy time by setting SADTALKER_REF_EYEBLINK to this
# baked path (see .env.example); leaving it empty disables --ref_eyeblink.
RUN bash /app/scripts/bootstrap_blink_ref.sh /app/assets/blink_ref.mp4 \
    && test -s /app/assets/blink_ref.mp4

EXPOSE 8000
# Default command = API; the worker service overrides it (see docker-compose.yml).
# --proxy-headers/--forwarded-allow-ips let url_for build correct public links
# when running behind nginx; no-op for direct access.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
