#!/usr/bin/env bash
# Download the Coqui XTTS v2 checkpoint (R3) into the xtts-weights volume.
# Idempotent: skips if the big model.pth is already present. Gated on
# TTS_ENGINE=xtts by the worker entrypoint so a Silero-only deploy stays lean.
#
# Uses the worker image's huggingface-cli (main env). Inference loads these files
# from the venv interpreter (see scripts/xtts_infer.py) — the download tool and
# the model loader live in different interpreters by design.
#
# Licence note: XTTS v2 is under the Coqui Public Model Licence (NON-COMMERCIAL).
# Fine for this test-task demo; flag before any production use.
set -euo pipefail

DEST_DIR="${XTTS_MODEL_DIR:-/opt/xtts/model}"
MODEL="$DEST_DIR/model.pth"

mkdir -p "$DEST_DIR"
if [ -s "$MODEL" ]; then
  echo "✅ XTTS v2 already present at $DEST_DIR"
  exit 0
fi

echo ">> downloading Coqui XTTS v2 -> $DEST_DIR"
# speakers_xtts.pth carries the built-in studio-speaker latents (needed for the
# non-cloning path); config.json + model.pth + vocab.json are the core model.
huggingface-cli download coqui/XTTS-v2 --local-dir "$DEST_DIR" \
  --include "config.json" "model.pth" "vocab.json" "speakers_xtts.pth" \
            "dvae.pth" "mel_stats.pth" "hash.md5"

# Sanity-check size (real checkpoint is ~1.8 GB; a 404/HTML error page is tiny).
if [ ! -s "$MODEL" ] || [ "$(stat -c%s "$MODEL")" -lt 1000000000 ]; then
  echo "ERROR: XTTS model.pth missing or implausibly small — aborting"; exit 1
fi
# speakers_xtts.pth is required for the built-in-speaker path; fail fast if absent.
if [ ! -s "$DEST_DIR/speakers_xtts.pth" ]; then
  echo "ERROR: speakers_xtts.pth missing — built-in speakers won't load"; exit 1
fi
echo "✅ XTTS v2 ready at $DEST_DIR"
