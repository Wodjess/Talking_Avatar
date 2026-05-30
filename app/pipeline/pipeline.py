"""End-to-end orchestration: text -> speech -> lip-synced video.

Runs inside the Celery worker. Every stage is logged and any failure is
recorded on the job so the API can report it. The heavy engines (TTS, lip-sync)
are module-level singletons, loaded once and reused across jobs.
"""
from __future__ import annotations

import time
from pathlib import Path

from .. import jobs
from ..catalog import resolve_avatar, resolve_voice_sample
from ..config import settings
from ..logging_conf import get_logger
from ..schemas import JobStatus
from . import tts
from .idle import resolve_driving_avatar
from .lipsync import get_engine


# F6-COR-2: persisted bool flags round-trip via HSET (int "0"/"1"), but a
# tampered / migrated record could carry literal "false"/"true" strings —
# `int("false")` raises, naive fallback `bool("false")` returns True. Map the
# known spellings explicitly; unknown values fall through to None so the
# engine uses its settings default rather than guessing.
_TRUTHY = frozenset({"1", "true", "yes", "on", "t", "y"})
_FALSY = frozenset({"0", "false", "no", "off", "f", "n", ""})


def _parse_optional_bool(raw) -> "bool | None":
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in _TRUTHY:
            return True
        if s in _FALSY:
            return False
    return None


def run_pipeline(job_id: str) -> None:
    jlog = get_logger("pipeline", job_id)
    job = jobs.get_job(job_id)
    if not job:
        jlog.error("job not found — aborting")
        return

    jobs.update_job(
        job_id,
        status=JobStatus.processing.value,
        stage="queued",
        progress=5,
    )
    started = time.monotonic()
    try:
        avatar_id = job.get("avatar_id") or None
        avatar_path: Path = resolve_avatar(avatar_id)
        # Use the lip-sync engine PERSISTED on the job (not the worker's live
        # setting) so the render matches the API's dedup decision across a
        # LIPSYNC_ENGINE flip / staggered restarts — like tts_engine/upscale/
        # avatar_mode below. A pre-R4 job has no field and was hashed without it,
        # so it unambiguously means the only pre-R4 engine: musetalk.
        lipsync_kind = (job.get("lipsync_engine") or "musetalk").lower()
        if lipsync_kind == "sadtalker":
            # R4: SadTalker synthesises head pose + blinks from the still photo
            # itself, so the R1 idle-loop is redundant AND counterproductive (it
            # would hand SadTalker a clip whose frame 0 it would merely re-use).
            # Feed the original portrait straight through.
            jlog.info("lipsync=sadtalker -> skipping R1 idle-loop (engine animates the still photo)")
        else:
            # R1: in video mode, animate a still portrait into a short idle loop
            # (subtle head sway + blink) so the head isn't frozen. No-op for video
            # avatars or image mode; degrades to the still image on failure. Use the
            # mode persisted at create time (falling back to settings for jobs that
            # predate the field) so the worker matches the API's dedup decision.
            avatar_path = resolve_driving_avatar(
                avatar_path,
                avatar_mode=job.get("avatar_mode") or settings.avatar_mode,
                job_id=job_id,
            )
        audio_path = settings.audio_dir / f"{job_id}.wav"
        out_path = settings.video_dir / f"{job_id}.mp4"

        jlog.info("stage 1/2: TTS")
        jobs.update_job(job_id, stage="tts", progress=15)
        # Select the TTS engine + (optional) clone reference persisted at create
        # time so the worker matches the API's dedup decision (mirrors
        # avatar_mode / upscale). Falls back to settings for pre-R3 jobs.
        tts_engine = (job.get("tts_engine") or settings.tts_engine or "silero").lower()
        speaker_wav = resolve_voice_sample(job.get("voice_sample") or None)
        duration = tts.get_engine(tts_engine).synthesize(
            text=job["text"],
            language=job["language"],
            voice=job["voice"],
            out_path=audio_path,
            speaker_wav=speaker_wav,
            job_id=job_id,
        )
        jobs.update_job(job_id, progress=35)

        # R6.c+d: pad the TTS audio with leading + trailing silence so SadTalker
        # produces idle frames (slack mouth, organic blinks, slow head pose) at
        # clip start/end rather than snapping in and out of speech. MuseTalk
        # would just freeze the mouth on silence, so we gate this on the
        # PERSISTED engine (matches the dedup decision). Pre-R6 jobs without
        # the field default to 0 and are unaffected. The hash captured this
        # value at create-time, AND THE WORKER READS `job.get("idle_padding_sec")`
        # below (NOT `settings.idle_padding_sec`) — so a flip of the env between
        # create and render doesn't change the actual rendered padding and can't
        # poison cached results.
        try:
            # Widen except to TypeError so a corrupt Redis value (list/dict from
            # a bad migration / external write) doesn't escape the guard.
            raw_padding = float(job.get("idle_padding_sec") or 0)
        except (TypeError, ValueError):
            raw_padding = 0.0
        # S2/O8: re-clamp at the worker boundary. The API-side Pydantic Field
        # ge=0/le=3 fires only when the value flows through Settings() — a
        # tampered Redis record or a legacy job hash could carry a value outside
        # the documented range. Mirror the bounds here.
        idle_padding = max(0.0, min(3.0, raw_padding))
        if idle_padding > 0 and lipsync_kind == "sadtalker":
            # O6/U4/C3: honour the documented `max_audio_seconds` hard cap. The
            # TTS engines already cap their output at this value; padding adds
            # 2·idle_padding ON TOP, so without this clamp a 60 s clip at
            # IDLE_PADDING_SEC=3 would produce a 66 s mp4, busting the contract
            # downstream consumers (and the README) assume.
            headroom = settings.max_audio_seconds - duration
            if headroom <= 0:
                jlog.info(
                    "audio at/over max_audio_seconds cap (%.2fs >= %.2fs) — skipping idle padding",
                    duration, settings.max_audio_seconds,
                )
                idle_padding = 0.0
            else:
                capped = min(idle_padding, headroom / 2.0)
                if capped < idle_padding:
                    jlog.info(
                        "idle padding clamped %.2f -> %.2f to honour max_audio_seconds=%s",
                        idle_padding, capped, settings.max_audio_seconds,
                    )
                idle_padding = capped
        if idle_padding > 0 and lipsync_kind == "sadtalker":
            from . import audio as audio_helpers

            jobs.update_job(job_id, stage="padding", progress=40)
            padded = settings.audio_dir / f"{job_id}_padded.wav"
            audio_helpers.pad_with_silence(
                audio_path, padded, lead_sec=idle_padding, tail_sec=idle_padding,
            )
            audio_path = padded
            duration += 2 * idle_padding
            jlog.info("audio padded with %.2fs lead+tail silence -> idle frames", idle_padding)

        jlog.info("stage 2/2: lip-sync")
        jobs.update_job(job_id, stage="lip_sync", progress=50)
        engine = get_engine(lipsync_kind)
        # F6 — per-job SadTalker overrides (None = use engine's settings
        # default). Same defensive-parse pattern as `idle_padding_sec` above:
        # a bad Redis value falls back to None, and the engine re-clamps at
        # its boundary.
        try:
            persisted_expr = job.get("sadtalker_expression_scale")
            sad_expr_override = (
                float(persisted_expr) if persisted_expr not in (None, "") else None
            )
        except (TypeError, ValueError):
            sad_expr_override = None
        # F6-COR-2: Redis HSET persists `int(bool)` as "0"/"1". A tampered
        # or migrated record carrying the literal strings "False"/"True" used
        # to silently round-trip wrong (`int("False")` raises, fallback
        # `bool("False")` = True). Map the known truthy/falsy spellings
        # explicitly; anything else falls back to None (engine default).
        sad_still_override = _parse_optional_bool(job.get("sadtalker_still"))
        # F6-COR-3: preprocess is now job-persisted (was settings-live).
        raw_preprocess = job.get("sadtalker_preprocess")
        sad_preprocess_override = (
            str(raw_preprocess).strip().lower() if raw_preprocess else None
        )
        engine.generate(
            avatar_path=avatar_path,
            audio_path=audio_path,
            out_path=out_path,
            fps=settings.video_fps,
            job_id=job_id,
            expression_scale=sad_expr_override,
            still_mode=sad_still_override,
            preprocess=sad_preprocess_override,
        )

        if not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError("lip-sync produced no output file")

        # R2: sharpen the face MuseTalk/LivePortrait softened. In place, graceful
        # (a failure keeps the lip-synced output). Use the flag persisted at
        # create time so the worker matches the API's dedup decision.
        from .upscale import maybe_restore

        upscale_mode = (job.get("upscale") or settings.upscale or "off").lower()
        if upscale_mode != "off":
            jobs.update_job(job_id, stage="upscale", progress=85)
        restored = maybe_restore(
            video=out_path, audio_path=audio_path, mode=upscale_mode, job_id=job_id
        )

        # R7-gaze: post-hoc microsaccade pass (mediapipe FaceMesh). Reads the
        # PERSISTED job value (not settings) so a worker mid-TTL flip can't
        # serve a "with gaze" cache entry rendered without it. The pass writes
        # IN PLACE on `out_path` (atomic os.replace inside the helper), so a
        # mid-run crash leaves the un-gazed mp4 intact. Failures DON'T fail
        # the job — gaze is a polish stage; we keep the un-gazed mp4 and log.
        #
        # ARENA FIX (HIGH 1+5): gaze MUST run BEFORE the finalize update_job —
        # otherwise status=done broadcasts a job whose hashed gaze flag is still
        # being applied (or about to fail), and `find_existing` in the gaze
        # window hands a parallel identical request the SAME job id (active
        # statuses include done) for an mp4 that doesn't match the gaze-hashed
        # cache key. Mirrors the R2 upscale ordering. `gaze_applied` is folded
        # into the same single finalize call so the persisted state matches
        # what status=done announces.
        gaze_mode = (job.get("gaze_pass") or "off").lower()
        gaze_applied = False
        if gaze_mode == "on":
            jobs.update_job(job_id, stage="gaze", progress=92)
            from .gaze import apply_gaze_pass

            try:
                gaze_applied = apply_gaze_pass(out_path, audio_path, job_id=job_id)
            except Exception as gexc:  # noqa: BLE001 — gaze must not break the job
                jlog.warning("gaze: pass failed (%s) — keeping un-gazed mp4", gexc)
                gaze_applied = False

        elapsed = time.monotonic() - started
        jobs.update_job(
            job_id,
            status=JobStatus.done.value,
            duration_sec=round(duration, 2),
            result_path=str(out_path),
            upscaled="1" if restored and upscale_mode != "off" else "0",
            # R7-gaze applied flag — mirrors R2's `upscaled` provenance pin.
            gaze_applied="1" if gaze_applied and gaze_mode == "on" else "0",
            stage="done",
            progress=100,
        )
        if upscale_mode != "off" and not restored:
            # Restoration was part of this request's dedup key but didn't run; the
            # mp4 is the un-restored baseline. Drop the reqhash pointer so an
            # identical future request re-attempts it rather than being served
            # this clip as if it were restored. The job stays valid by id.
            jobs.drop_dedup_mapping(job.get("req_hash"))
            jlog.warning("upscale: restoration did not run — dropped dedup pointer for retry")
        if gaze_mode == "on" and not gaze_applied:
            # Parallel to the R2 upscale-not-applied path: gaze was hashed
            # in but didn't run, so the cached mp4 isn't truly "with gaze".
            # Drop the dedup pointer so a re-request re-attempts it.
            jobs.drop_dedup_mapping(job.get("req_hash"))
            jlog.warning("gaze: pass skipped — dropped dedup pointer for retry")
        jlog.info("done in %.1fs -> %s", elapsed, out_path.name)

    except Exception as exc:  # noqa: BLE001 — top-level pipeline guard
        jlog.exception("pipeline failed")
        # F1 LLM-Arena U4: leave `progress` null on failure so a frontend
        # that naively gates on `progress === 100` doesn't mistake the
        # terminal-failed state for done. `status='failed' + stage='failed'`
        # are the authoritative signals.
        jobs.update_job(
            job_id,
            status=JobStatus.failed.value,
            error=f"{type(exc).__name__}: {exc}",
            stage="failed",
            progress=None,
        )
