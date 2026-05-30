#!/usr/bin/env bash
# Worker entrypoint: ensure model weights exist (downloaded once into the
# mounted volume), then start the Celery worker.
#
# GPU note: --pool=solo runs one task in the main process with NO fork. CUDA
# does not survive prefork, so solo is the safe pool for a GPU worker (and we
# process one job at a time anyway).
set -e

# --- R5: REALISM_PRESET expansion -------------------------------------------
# Mirrors app/config.py:_PRESETS — keep them in sync (tests/test_realism_preset.py
# parses this block to enforce parity). Resolve BEFORE the weight-fetch gates
# below so a `REALISM_PRESET=max` deploy correctly fetches every engine's
# weights. Individual env vars still win because `:=` only assigns when unset.
# STRICT input contract: exact-case lowercase, no whitespace — matches the
# Python side (config.py:_apply_realism_preset), so an operator who types
# `REALISM_PRESET=Max` gets the same FATAL on BOTH api and worker rather than
# a split-brain "api up / worker FATAL".
case "${REALISM_PRESET:-}" in
  balanced)
    : "${AVATAR_MODE:=video}"
    : "${UPSCALE:=gfpgan}"
    : "${TTS_ENGINE:=silero}"
    : "${LIPSYNC_ENGINE:=musetalk}"
    ;;
  max)
    : "${AVATAR_MODE:=video}"
    : "${UPSCALE:=gfpgan}"
    : "${TTS_ENGINE:=xtts}"
    : "${LIPSYNC_ENGINE:=sadtalker}"
    ;;
  ""|none|off) : ;;
  *)
    # printf '%q' escapes terminal-control / ANSI bytes in the operator-typed
    # value so a malformed REALISM_PRESET can't smuggle escape sequences into
    # docker logs / journald.
    printf '[entrypoint] FATAL: REALISM_PRESET=%q unknown (valid: balanced|max | "" | none | off)\n' \
        "${REALISM_PRESET}" >&2
    exit 1
    ;;
esac
export AVATAR_MODE UPSCALE TTS_ENGINE LIPSYNC_ENGINE
# R4-blink fix tunable — surface it so an operator who set REALISM_PRESET=max
# (and only that) sees the value the SadTalker subprocess actually receives.
echo "[entrypoint] resolved engines: AVATAR_MODE=${AVATAR_MODE:-image} UPSCALE=${UPSCALE:-off} TTS_ENGINE=${TTS_ENGINE:-silero} LIPSYNC_ENGINE=${LIPSYNC_ENGINE:-musetalk} SADTALKER_EXPRESSION_SCALE=${SADTALKER_EXPRESSION_SCALE:-1.3} SADTALKER_REF_EYEBLINK=${SADTALKER_REF_EYEBLINK:-off} IDLE_PADDING_SEC=${IDLE_PADDING_SEC:-0.4} GAZE_PASS=${GAZE_PASS:-off} (REALISM_PRESET='${REALISM_PRESET:-}')"
# --- end R5 preset block (sentinel for tests/test_realism_preset.py) -------

# H4: fail-fast guard for a common SadTalker mis-deploy: enabling the engine's
# own --enhancer would runtime-fetch unprovisioned GFPGAN/RestoreFormer weights
# on the shared prod GPU. SadTalkerEngine.warmup() ALREADY rejects this, but
# warmup runs lazily on the first job — surface the misconfig at container boot
# instead of crashing job #1. UPSCALE=gfpgan (R2) handles sharpening orthogonally.
if [ "${LIPSYNC_ENGINE:-musetalk}" = "sadtalker" ] && [ -n "${SADTALKER_ENHANCER:-}" ]; then
  printf '[entrypoint] FATAL: SADTALKER_ENHANCER=%q is not supported (weights not provisioned). Use UPSCALE=gfpgan for face restoration.\n' \
      "${SADTALKER_ENHANCER}" >&2
  exit 1
fi

# R6.a: same fail-fast pattern for the SadTalker --ref_eyeblink reference clip.
# SadTalkerEngine.warmup() validates this lazily on the first job; surface a
# missing file at container boot so the `restart: unless-stopped` policy
# actually CrashLoops on a misconfig instead of silently failing every job.
# Only when SadTalker is the lip-sync engine — a musetalk deploy with a
# leftover REF_EYEBLINK env can stay green.
if [ "${LIPSYNC_ENGINE:-musetalk}" = "sadtalker" ] && [ -n "${SADTALKER_REF_EYEBLINK:-}" ] && [ ! -f "${SADTALKER_REF_EYEBLINK}" ]; then
  printf '[entrypoint] FATAL: SADTALKER_REF_EYEBLINK=%q does not exist (provision the blink-reference clip before flipping the env on; see scripts/bootstrap_blink_ref.sh).\n' \
      "${SADTALKER_REF_EYEBLINK}" >&2
  exit 1
fi

# Fail fast if GPU passthrough is broken — otherwise the worker silently runs
# fp16 MuseTalk/TTS on CPU (extremely slow / can error) and looks "just slow".
if [ "${DEVICE:-cuda}" = "cuda" ]; then
  if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[entrypoint] FATAL: DEVICE=cuda but no GPU visible (check nvidia-container-toolkit / rootless CDI passthrough)"
    exit 1
  fi
  echo "[entrypoint] GPU visible to torch ✔"
fi

echo "[entrypoint] ensuring MuseTalk weights are present..."
bash /app/scripts/download_models.sh

# R1: only fetch LivePortrait weights (~1 GB) when idle-loop video mode is on,
# so a baseline (image-mode) deploy stays lean.
if [ "${AVATAR_MODE:-image}" = "video" ]; then
  echo "[entrypoint] AVATAR_MODE=video -> ensuring LivePortrait weights are present..."
  bash /app/scripts/download_liveportrait.sh
fi

# R2: only fetch the GFPGAN restorer weight (~333 MB) when face restoration is on.
if [ "${UPSCALE:-off}" != "off" ]; then
  echo "[entrypoint] UPSCALE=${UPSCALE} -> ensuring GFPGAN weights are present..."
  bash /app/scripts/download_gfpgan.sh
  # Sweep orphan restore temps left by a hard-kill / OOM mid-encode (the data
  # volume persists across container restarts). || true: don't abort under set -e
  # if the dir doesn't exist yet on first boot.
  find /app/data/video -maxdepth 1 -name '*.gfpgan.tmp.mp4' -delete 2>/dev/null || true
fi

# R3: only fetch the XTTS v2 checkpoint (~1.8 GB) when the XTTS engine is active.
if [ "${TTS_ENGINE:-silero}" = "xtts" ]; then
  echo "[entrypoint] TTS_ENGINE=xtts -> ensuring XTTS v2 weights are present..."
  bash /app/scripts/download_xtts.sh
fi

# R4: only fetch SadTalker checkpoints (~1 GB) when the SadTalker engine is active.
if [ "${LIPSYNC_ENGINE:-musetalk}" = "sadtalker" ]; then
  echo "[entrypoint] LIPSYNC_ENGINE=sadtalker -> ensuring SadTalker weights are present..."
  bash /app/scripts/download_sadtalker.sh
  # Sweep orphan per-job render dirs left by a hard-kill / OOM mid-render (the
  # data volume persists across restarts). || true: tolerate a missing dir on
  # first boot under set -e.
  find /app/data/video -maxdepth 1 -type d -name '_sadwork_*' -exec rm -rf {} + 2>/dev/null || true
fi

# R3: reap uploaded voice-clone reference clips older than a day so the (public,
# unauthenticated) /voice-samples endpoint can't grow the data volume without
# bound. A finished job's cached mp4 is served without re-reading its sample, so
# expiring old clips is safe (matches the 24h result TTL). || true: tolerate a
# missing dir on first boot under set -e.
find /app/data/voice_samples -maxdepth 1 -type f -mtime +1 -delete 2>/dev/null || true

# R6.c+d: sweep orphan idle-padded TTS audio files older than a day so the
# unbounded /jobs endpoint can't grow the audio dir without bound, matching
# the 24h result TTL. Reuses the same R2/R4 sweep pattern (orphan temps left
# by hard-kill / OOM mid-render).
find /app/data/audio -maxdepth 1 -type f -name '*_padded.wav' -mtime +1 -delete 2>/dev/null || true

# F1 LLM-Arena O1+O7+S6: sweep orphan files F1 added or whose lifetime now
# matters. Without DELETE traffic the result_ttl_seconds (24h) drops only the
# Redis hash — the on-disk mp4/audio/wav/jpeg stay forever otherwise. The
# pattern matches R2/R4/R6 sweeps: mtime > 1d aligns with the documented
# result TTL.
#  - {job_id}.mp4: raw lip-sync output (worker write target)
#  - {job_id}.wav: raw TTS output (paired with the padded sibling above)
#  - posters/{job_id}.jpg: F1d first-frame cache
#  - previews/{stem}.jpg: F1a avatar preview cache (longer-lived since
#    avatars are persistent assets — 30 days)
find /app/data/video   -maxdepth 1 -type f -name '*.mp4' ! -name '*.tmp.mp4' -mtime +1  -delete 2>/dev/null || true
find /app/data/audio   -maxdepth 1 -type f -name '*.wav'                       -mtime +1  -delete 2>/dev/null || true
find /app/data/posters -maxdepth 1 -type f -name '*.jpg'                       -mtime +1  -delete 2>/dev/null || true
find /app/data/previews -maxdepth 1 -type f -name '*.jpg'                      -mtime +30 -delete 2>/dev/null || true
# F7: soft-deleted uploads quarantined under data/uploads/.trash/ — bound the
# recovery window to 30d (same as the preview TTL above). Without this, public
# unauth DELETE /avatars/{id} churn would grow the dir without limit.
find /app/data/uploads/.trash -maxdepth 1 -type f                              -mtime +30 -delete 2>/dev/null || true

# R7-gaze: GAZE_PASS=on but venv missing is a misconfig — fail fast at boot
# instead of every SadTalker job losing the polish stage silently. Parallel
# to the SADTALKER_REF_EYEBLINK + SADTALKER_ENHANCER guards above.
if [ "${GAZE_PASS:-off}" = "on" ] && [ ! -x "/opt/gaze-venv/bin/python" ]; then
  echo "[entrypoint] FATAL: GAZE_PASS=on but /opt/gaze-venv/bin/python missing — rebuild the image to provision the gaze venv." >&2
  exit 1
fi

# Bound the worker's CUDA allocator so a resident GFPGAN + a re-launching MuseTalk
# subprocess can't fragment/grow without limit alongside neighboring workloads on
# the shared GPU. expandable_segments is a low-risk, recommended torch setting.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[entrypoint] starting Celery worker (solo pool)..."
exec celery -A app.celery_app:celery_app worker --loglevel=INFO --pool=solo
