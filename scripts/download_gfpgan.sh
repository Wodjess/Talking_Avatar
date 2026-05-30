#!/usr/bin/env bash
# Download the GFPGANv1.4 restorer weight (R2) into the gfpgan-weights volume.
# Idempotent: skips if already present. The smaller facexlib detect/parse
# weights are baked into the image at build time, so only this ~333MB file is
# fetched at runtime — gated on UPSCALE != off by the worker entrypoint.
set -euo pipefail

DEST_DIR="${GFPGAN_WEIGHTS_DIR:-/opt/gfpgan/weights}"
DEST="$DEST_DIR/GFPGANv1.4.pth"
# v1.4 is published under the v1.3.0 release tag upstream (a known quirk).
URL="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"

mkdir -p "$DEST_DIR"
if [ -s "$DEST" ]; then
  echo "✅ GFPGANv1.4 already present at $DEST"
  exit 0
fi

echo ">> downloading GFPGANv1.4.pth -> $DEST"
curl -fSL "$URL" -o "$DEST.tmp"
# Sanity-check size (real weight is ~333MB; a 404/HTML error page is tiny).
if [ "$(stat -c%s "$DEST.tmp")" -lt 100000000 ]; then
  echo "ERROR: downloaded GFPGAN weight is implausibly small — aborting"; rm -f "$DEST.tmp"; exit 1
fi
# Integrity check (defense-in-depth against an upstream retag / tampered mirror):
# verified sha256 of the v1.3.0-release GFPGANv1.4.pth. Overridable via env; set
# to empty to skip (e.g. if upstream legitimately republishes a new digest).
EXPECT="${GFPGAN_SHA256:-e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad}"
if [ -n "$EXPECT" ] && command -v sha256sum >/dev/null 2>&1; then
  echo "$EXPECT  $DEST.tmp" | sha256sum -c - \
    || { echo "ERROR: GFPGAN weight sha256 mismatch — aborting"; rm -f "$DEST.tmp"; exit 1; }
fi
mv "$DEST.tmp" "$DEST"
echo "✅ GFPGANv1.4 ready at $DEST"
