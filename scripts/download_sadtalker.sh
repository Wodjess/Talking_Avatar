#!/usr/bin/env bash
# Download SadTalker (R4) checkpoints into the sadtalker checkpoints volume.
# Idempotent (skips present files); gated on LIPSYNC_ENGINE=sadtalker by the
# worker entrypoint so a non-SadTalker deploy stays lean. Fetches the safetensors
# for the configured render size (256|512) + both mapping nets (the safetensors
# inference path; the legacy multi-GB facevid2vid/wav2lip weights are NOT needed).
set -euo pipefail

REPO="${SADTALKER_REPO:-/opt/SadTalker}"
DEST="$REPO/checkpoints"
SIZE="${SADTALKER_SIZE:-256}"
REL="https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc"

case "$SIZE" in
  256|512) ;;
  *) echo "ERROR: SADTALKER_SIZE must be 256 or 512 (got '$SIZE')"; exit 1 ;;
esac

mkdir -p "$DEST"

dl() {  # url out minbytes
  local url="$1" out="$2" min="$3"
  if [ -s "$out" ] && [ "$(stat -c%s "$out")" -ge "$min" ]; then
    echo "✅ present: $(basename "$out")"; return 0
  fi
  echo ">> downloading $(basename "$out")"
  curl -fSL "$url" -o "$out"
  if [ ! -s "$out" ] || [ "$(stat -c%s "$out")" -lt "$min" ]; then
    echo "ERROR: $(basename "$out") missing or implausibly small (a 404/HTML page?)"; exit 1
  fi
}

dl "$REL/SadTalker_V0.0.2_${SIZE}.safetensors" "$DEST/SadTalker_V0.0.2_${SIZE}.safetensors" 500000000
dl "$REL/mapping_00109-model.pth.tar" "$DEST/mapping_00109-model.pth.tar" 100000000
dl "$REL/mapping_00229-model.pth.tar" "$DEST/mapping_00229-model.pth.tar" 100000000

# NOTE: SadTalker's crop/landmark step uses facexlib (retinaface_resnet50 +
# awing_fan), NOT the face-alignment library. Those weights are baked into the
# image at build time (see Dockerfile 4e), so no runtime fetch is needed here.

echo "✅ SadTalker checkpoints ready in $DEST (size=$SIZE)"
