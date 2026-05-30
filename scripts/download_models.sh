#!/usr/bin/env bash
# Download the weights MuseTalk needs for INFERENCE (v1.5) into $MUSETALK_DIR/models.
# Idempotent: existing files are skipped, so it's safe to run on every startup.
# Skips training-only weights (syncnet ~1.5GB) and the v1.0 UNet (~3.4GB).
# S3FD is pre-baked into the image (see Dockerfile), not here.
set -euo pipefail

MUSETALK_DIR="${MUSETALK_DIR:-/opt/MuseTalk}"
cd "$MUSETALK_DIR"
CKPT="models"
mkdir -p "$CKPT/musetalkV15" "$CKPT/dwpose" "$CKPT/face-parse-bisent" "$CKPT/sd-vae" "$CKPT/whisper"

echo ">> MuseTalk V1.5 UNet"
huggingface-cli download TMElyralab/MuseTalk --local-dir "$CKPT" \
  --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"

echo ">> SD-VAE (sd-vae-ft-mse)"
huggingface-cli download stabilityai/sd-vae-ft-mse --local-dir "$CKPT/sd-vae" \
  --include "config.json" "diffusion_pytorch_model.bin"

echo ">> Whisper tiny (feature extractor + weights)"
# include both .bin and .safetensors so a future HF migration doesn't leave an
# incomplete dir (the worker loads this offline, no network fallback).
huggingface-cli download openai/whisper-tiny --local-dir "$CKPT/whisper" \
  --include "config.json" "pytorch_model.bin" "model.safetensors" "preprocessor_config.json"
if [ ! -f "$CKPT/whisper/pytorch_model.bin" ] && [ ! -f "$CKPT/whisper/model.safetensors" ]; then
  echo "ERROR: whisper weights missing (neither pytorch_model.bin nor model.safetensors)"; exit 1
fi

echo ">> DWPose ONNX (detector + pose) — replaces mmpose"
huggingface-cli download yzd-v/DWPose --local-dir "$CKPT/dwpose" \
  --include "yolox_l.onnx" "dw-ll_ucoco_384.onnx"

echo ">> Face-parse BiSeNet + resnet18"
BISENET="$CKPT/face-parse-bisent/79999_iter.pth"
if [ ! -f "$BISENET" ]; then
  gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O "$BISENET"
fi
# gdown can silently write a Google-Drive HTML interstitial (quota/virus-scan)
# and exit 0; validate it's a real checkpoint or fail fast so we never boot broken.
if ! python -c "import torch; torch.load('$BISENET', map_location='cpu')" >/dev/null 2>&1; then
  echo "ERROR: $BISENET is not a valid checkpoint (gdown likely returned HTML). Removing."
  rm -f "$BISENET"; exit 1
fi
if [ ! -f "$CKPT/face-parse-bisent/resnet18-5c106cde.pth" ]; then
  curl -fsSL https://download.pytorch.org/models/resnet18-5c106cde.pth \
    -o "$CKPT/face-parse-bisent/resnet18-5c106cde.pth"
fi

echo "✅ Inference weights ready in $MUSETALK_DIR/$CKPT"
