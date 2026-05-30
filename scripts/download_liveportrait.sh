#!/usr/bin/env bash
# Download the weights LivePortrait needs for the HUMAN portrait pipeline (R1)
# into $LIVEPORTRAIT_DIR/pretrained_weights. Idempotent: existing files skipped.
# Skips the animal pipeline (liveportrait_animals/, xpose.pth) entirely — we
# never run inference_animals.py, so its custom-CUDA op is never needed.
set -euo pipefail

LIVEPORTRAIT_DIR="${LIVEPORTRAIT_DIR:-/opt/LivePortrait}"
DEST="$LIVEPORTRAIT_DIR/pretrained_weights"
mkdir -p "$DEST"

echo ">> LivePortrait human weights (base_models + retargeting + landmark) + InsightFace buffalo_l"
huggingface-cli download KlingTeam/LivePortrait --local-dir "$DEST" \
  --include "liveportrait/*" "insightface/*"

# Fail fast if a key module is missing, so the worker never boots half-installed.
need=(
  "$DEST/liveportrait/base_models/appearance_feature_extractor.pth"
  "$DEST/liveportrait/base_models/warping_module.pth"
  "$DEST/liveportrait/base_models/spade_generator.pth"
  "$DEST/liveportrait/base_models/motion_extractor.pth"
  "$DEST/insightface/models/buffalo_l/det_10g.onnx"
)
missing=()
for f in "${need[@]}"; do
  [ -f "$f" ] || missing+=("$f")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "ERROR: LivePortrait weights incomplete — missing:"; printf '  %s\n' "${missing[@]}"; exit 1
fi

echo "✅ LivePortrait human weights ready in $DEST"
