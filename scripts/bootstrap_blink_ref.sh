#!/usr/bin/env bash
# Provision the reference clip SadTalker's --ref_eyeblink consumes (R6.a).
# Picks the first stock SadTalker example clip (Apache-2.0, baked into the
# image at /opt/SadTalker/examples/ref_video by the SadTalker clone step in
# the Dockerfile), trims the first ~3 s, downscales for the runtime read, and
# writes /app/assets/blink_ref.mp4. Runs at IMAGE BUILD TIME so the file lives
# in the image layer and survives `docker compose up --force-recreate`
# (operational finding O1: /app/assets/ is image-baked, NOT a volume mount —
# a runtime `docker compose exec ... ffmpeg ... /app/assets/blink_ref.mp4`
# would be wiped by the next recreate).
#
# Operators do NOT call this script. The Dockerfile invokes it once per build
# alongside the avatar-seed step. After build, set SADTALKER_REF_EYEBLINK in
# the deploy env to point at the baked path:
#   SADTALKER_REF_EYEBLINK=/app/assets/blink_ref.mp4
# Leaving the env empty disables --ref_eyeblink (R5-behaviour baseline).

set -euo pipefail

SADTALKER_REPO="${SADTALKER_REPO:-/opt/SadTalker}"
OUT_DEFAULT="/app/assets/blink_ref.mp4"
OUT="${1:-${OUT_DEFAULT}}"
DURATION_SEC="${BLINK_REF_DURATION_SEC:-3}"
WIDTH="${BLINK_REF_WIDTH:-512}"

src_dir="${SADTALKER_REPO}/examples/ref_video"
if [ ! -d "${src_dir}" ]; then
  echo "[bootstrap_blink_ref] FATAL: SadTalker ref_video dir missing at ${src_dir}" >&2
  echo "(Has /opt/SadTalker been cloned? See Dockerfile section 4e.)" >&2
  exit 1
fi

# Prefer a deterministic source (alphabetically first) so rebuilds produce the
# same clip — better for caching downstream weights/dedup keys that key off
# the ref_eyeblink path string (the file content doesn't drift across builds).
src="$(find "${src_dir}" -maxdepth 1 -type f -name '*.mp4' | sort | head -n1)"
if [ -z "${src}" ]; then
  echo "[bootstrap_blink_ref] FATAL: no mp4 in ${src_dir}" >&2
  exit 1
fi

mkdir -p "$(dirname "${OUT}")"
echo "[bootstrap_blink_ref] trimming ${src} -> ${OUT} (first ${DURATION_SEC}s, scale ${WIDTH}:-2)"
# -an strips audio (SadTalker only needs the visual blink track; audio drives
# expression separately at runtime). yuv420p keeps the encode browser-safe in
# case the file is ever exposed.
ffmpeg -y -loglevel error \
  -t "${DURATION_SEC}" -i "${src}" \
  -an -vf "scale=${WIDTH}:-2" \
  -c:v libx264 -pix_fmt yuv420p \
  "${OUT}"

# Loud build-time verification (operational finding B2): a silent build
# success without the actual file would leave the runtime to FATAL at
# entrypoint (O2) on the first deploy that flips SADTALKER_REF_EYEBLINK on.
if [ ! -s "${OUT}" ]; then
  echo "[bootstrap_blink_ref] FATAL: ${OUT} not produced or empty" >&2
  exit 1
fi
echo "[bootstrap_blink_ref] ok: $(stat -c%s "${OUT}") bytes at ${OUT}"
