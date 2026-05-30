"""Redis-backed job store with request de-duplication.

A job is a Redis hash at ``job:{id}``. An identical request (same text, voice,
language and avatar) is mapped via ``reqhash:{sha}`` -> job_id so we never run
the pipeline twice for the same input — this is the caching / dedup requirement.
Failed jobs do not block regeneration: their dedup mapping is dropped on lookup.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Optional

import redis

from .config import settings
from .schemas import JobStatus

_ACTIVE_STATUSES = {JobStatus.queued.value, JobStatus.processing.value, JobStatus.done.value}


@lru_cache
def _client() -> redis.Redis:
    return redis.Redis.from_url(settings.redis_url, decode_responses=True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def request_hash(
    text: str,
    language: str,
    voice: str,
    avatar_id: str,
    avatar_mode: str,
    upscale: str,
    tts_engine: str,
    voice_sample: str,
    lipsync_engine: str,
    sadtalker_expression_scale: float,
    idle_padding_sec: float,
    sadtalker_ref_eyeblink: str,
    sadtalker_still: bool,
    sadtalker_preprocess: str,
    gaze_pass: str,
) -> str:
    # avatar_mode, upscale, tts_engine, voice_sample, lipsync_engine,
    # sadtalker_expression_scale (R5), idle_padding_sec (R6.c+d),
    # sadtalker_ref_eyeblink (R6.a), sadtalker_still (F6) AND
    # sadtalker_preprocess (R7) are all part of the key: the SAME text+avatar
    # yields a different video in image vs video mode, with vs without
    # restore, Silero vs XTTS, per cloned clip, MuseTalk vs SadTalker, at
    # different expression intensities (R5), padded with vs without idle
    # silence (R6 — different start/end frames + total length), at different
    # blink-reference clips (R6.a — distinct blink rhythms), with vs without
    # `--still` head-motion damping (F6 — distinct head trajectories), and at
    # different preprocess modes (R7 — full vs extfull → different boundary
    # framing, head-tear severity). Each combination owns its own cache entry,
    # else flipping a flag would serve a stale clip. We hash the PATH STRING,
    # not the file contents: a deploy that wants a new blink cadence under the
    # same env value should use a versioned filename (blink_ref_v2.mp4). NOTE:
    # `realism_preset` itself is deliberately NOT hashed (it's a pure
    # resolution mechanism for the four engine fields, and those fields ARE
    # hashed). Branching on the preset name in this hash would silently desync
    # a deploy where the preset and individual flags both point at the same
    # engines.
    payload = json.dumps(
        {
            "text": text,
            "language": language,
            "voice": voice,
            "avatar_id": avatar_id,
            "avatar_mode": avatar_mode,
            "upscale": upscale,
            "tts_engine": tts_engine,
            "voice_sample": voice_sample,
            "lipsync_engine": lipsync_engine,
            "sadtalker_expression_scale": round(sadtalker_expression_scale, 4),
            "idle_padding_sec": round(idle_padding_sec, 3),
            "sadtalker_ref_eyeblink": sadtalker_ref_eyeblink,
            "sadtalker_still": bool(sadtalker_still),
            "sadtalker_preprocess": (sadtalker_preprocess or "").lower(),
            "gaze_pass": (gaze_pass or "off").lower(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _job_key(job_id: str) -> str:
    return f"job:{job_id}"


def _hash_key(req_hash: str) -> str:
    return f"reqhash:{req_hash}"


# F1f: sorted set indexing jobs newest-first for the queue / history endpoint.
# Members are job_ids, scores are Redis-side INCR counters — *not* epoch — so a
# burst of identical-microsecond ZADDs can't collide on the score and silently
# drop members during exclusive-bound pagination (F1 LLM-Arena C1: float
# representation at the 1.78e15 epoch-µs scale has ~1 µs ULP, so concurrent
# creates collided in 60% of tight-loop samples on the dev host). INCR also
# sidesteps wall-clock skew at GC time (F1 LLM-Arena CR-X3). A job appearing
# in this set isn't authoritative for membership — `job:{id}` is — but the set
# IS authoritative for ordering and pagination cursors.
_INDEX_KEY = "jobs:index"
_INDEX_SEQ_KEY = "jobs:seq"
# Hard cap on the index size (O4): under burst the zset trims oldest-first to
# this many newest members, so a runaway POST loop can't OOM Redis. 10 000 is
# generous for a demo; well within the 24h TTL window.
_INDEX_MAX_SIZE = 10_000


def _index_score(r: "redis.Redis") -> int:
    """Monotonic per-process Redis INCR counter — collision-free across the
    1.78e15 µs ULP that bit `epoch * 1_000_000` (C1). Returned as int (Redis
    `INCR` reply); ZADD stores it as a float internally, which we treat as
    opaque on the cursor wire."""
    return int(r.incr(_INDEX_SEQ_KEY))


def find_existing(req_hash: str) -> Optional[str]:
    """Return job_id of an active (queued/processing/done) identical job, if any."""
    r = _client()
    job_id = r.get(_hash_key(req_hash))
    if not job_id:
        return None
    job = r.hgetall(_job_key(job_id))
    if job and job.get("status") in _ACTIVE_STATUSES:
        return job_id
    # Stale or failed -> let the caller create a fresh job.
    r.delete(_hash_key(req_hash))
    return None


def create_job(
    *, text: str, language: str, voice: str, avatar_id: str,
    voice_sample: str = "", title: str = "",
    expression_scale: Optional[float] = None,
    idle_padding_sec: Optional[float] = None,
    still_mode: Optional[bool] = None,
    gaze_pass: Optional[str] = None,
) -> tuple[str, bool]:
    """Create a job or return an existing identical one. Returns (job_id, cached).

    `title` is metadata and is NOT part of the dedup hash — two identical
    requests with different titles still cache-hit to the original job's
    title. That's intentional: the rendered mp4 is the same, only the UI label
    differs. The frontend should treat title as a hint, not a guarantee.

    F6 — `expression_scale`, `idle_padding_sec`, `still_mode` are per-job
    overrides. None means "use the deploy's SADTALKER_* env defaults". When
    provided the value enters the dedup hash AND is persisted on the job hash
    (overriding R5/R6's settings-live pattern for these knobs), so the worker
    reads back exactly what the API priced into the cache key.
    """
    r = _client()
    # Capture the flags ONCE so the values we hash are the same values we persist
    # on the job; the worker reads them back from the record (not its own
    # settings), which keeps API and worker in lockstep across restarts.
    # Normalise to lower-case so the cache key matches the value execution
    # actually uses everywhere (engine factories + idle-skip lowercase too).
    # Otherwise LIPSYNC_ENGINE=SadTalker vs sadtalker would produce two distinct
    # cache entries for byte-identical output.
    avatar_mode = (settings.avatar_mode or "").lower()
    upscale = (settings.upscale or "").lower()
    tts_engine = (settings.tts_engine or "").lower()
    lipsync_engine = (settings.lipsync_engine or "").lower()
    # F6: per-job overrides win; otherwise fall back to deploy defaults.
    # Round BEFORE hashing AND persisting so a sub-ms float wobble can't
    # split-brain (hash captured 0.400, persisted 0.4001 — R6 E2 finding).
    # F6-COR-1: round expression_scale on BOTH paths — earlier this commit
    # the persist path was missed, recreating the E2 asymmetry for the new
    # field. Round to 4 decimals (matching `request_hash`).
    resolved_expression_scale = round(
        float(
            expression_scale if expression_scale is not None
            else settings.sadtalker_expression_scale
        ),
        4,
    )
    resolved_idle_padding = round(
        float(
            idle_padding_sec if idle_padding_sec is not None
            else settings.idle_padding_sec
        ),
        3,
    )
    resolved_still = bool(
        still_mode if still_mode is not None else settings.sadtalker_still
    )
    # F6-COR-3: `sadtalker_preprocess` was settings-live but in the hash —
    # an operator flip between create and run produced a render that
    # mismatched its priced hash. Persist on the job hash so the worker
    # reads exactly what the API priced, mirroring the F6 expression_scale /
    # still pattern.
    resolved_preprocess = (settings.sadtalker_preprocess or "").lower()
    # R7-gaze: post-hoc pass is orthogonal to engine choice — it runs on the
    # final mp4 regardless of how the frames were produced. Override wins;
    # otherwise fall back to deploy default (off-by-default). Normalised before
    # hashing so "ON"/"on"/"On" dedup to the same entry.
    resolved_gaze = (
        gaze_pass if gaze_pass is not None else settings.gaze_pass
    )
    resolved_gaze = (resolved_gaze or "off").lower()
    # F6-COR-5: under MuseTalk / Dummy the F6 + R7 SadTalker knobs are dead
    # state — the engine ignores them. Coerce to a fixed sentinel before
    # hashing so two MuseTalk requests differing only in expression_scale
    # don't split the cache despite producing byte-identical mp4. (We DO
    # persist the resolved values on the job hash — they're cheap and
    # round-trip in the F1 health endpoint surface if the deploy ever
    # flips engines mid-TTL.)
    if lipsync_engine == "sadtalker":
        hash_expression_scale = resolved_expression_scale
        hash_idle_padding = resolved_idle_padding
        hash_still = resolved_still
        hash_preprocess = resolved_preprocess
    else:
        # SadTalker-specific knobs collapse to zero in the cache key under
        # other engines. ANY non-default value gets folded to the default
        # so MuseTalk + expression_scale=2.0 dedups with MuseTalk + no
        # override.
        hash_expression_scale = 0.0
        hash_idle_padding = 0.0
        hash_still = False
        hash_preprocess = ""
    # R6.a: ref_eyeblink path enters the dedup hash so flipping the env yields
    # a fresh cache entry. We deliberately DO NOT persist it on the job hash
    # (mirrors the path-vs-numeric distinction). Persisting without reading
    # was dead state in R6 v1 (LLM-Arena C1).
    sadtalker_ref_eyeblink = settings.sadtalker_ref_eyeblink or ""
    req_hash = request_hash(
        text, language, voice, avatar_id, avatar_mode, upscale, tts_engine,
        voice_sample, lipsync_engine, hash_expression_scale,
        hash_idle_padding, sadtalker_ref_eyeblink, hash_still,
        hash_preprocess, resolved_gaze,
    )

    existing = find_existing(req_hash)
    if existing:
        return existing, True

    job_id = uuid.uuid4().hex
    # Atomically claim the dedup pointer. Under concurrent identical requests
    # only the SET-NX winner creates+enqueues the job; losers return its id.
    won = r.set(_hash_key(req_hash), job_id, nx=True, ex=settings.result_ttl_seconds)
    if not won:
        other = r.get(_hash_key(req_hash))
        if other:
            return other, True
        # Mapping vanished between find_existing and now (rare) — claim it.
        r.set(_hash_key(req_hash), job_id, ex=settings.result_ttl_seconds)

    now = _now()
    r.hset(
        _job_key(job_id),
        mapping={
            "job_id": job_id,
            "status": JobStatus.queued.value,
            "text": text,
            "title": title or "",
            "language": language,
            "voice": voice,
            "avatar_id": avatar_id,
            "avatar_mode": avatar_mode,
            "upscale": upscale,
            "tts_engine": tts_engine,
            "voice_sample": voice_sample,
            "lipsync_engine": lipsync_engine,
            "idle_padding_sec": resolved_idle_padding,
            # F6 — persisted so worker reads exactly what the API hashed.
            "sadtalker_expression_scale": resolved_expression_scale,
            "sadtalker_still": int(resolved_still),
            # F6-COR-3: preprocess on job hash so an env flip mid-render
            # doesn't desync (was settings-live, now job-persisted to mirror
            # expression_scale's pattern).
            "sadtalker_preprocess": resolved_preprocess,
            # R7-gaze: persist so the worker reads exactly what the API hashed.
            "gaze_pass": resolved_gaze,
            "req_hash": req_hash,
            "created_at": now,
            "updated_at": now,
        },
    )
    r.expire(_job_key(job_id), settings.result_ttl_seconds)
    # F1f: register in the jobs index for the GET /jobs queue endpoint. The
    # zset has NO Redis TTL (sorted-set member expiry isn't a thing); GC fires
    # lazily on every list_jobs read — when an iterated member's hash has
    # already TTL'd off, list_jobs zrems it. The HARD cap below also trims
    # oldest-first whenever a burst pushes the index past _INDEX_MAX_SIZE,
    # so the zset can't grow without bound between reads (F1 LLM-Arena O4).
    pipe = r.pipeline()
    pipe.zadd(_INDEX_KEY, {job_id: _index_score(r)})
    # ZREMRANGEBYRANK 0 -(N+1) keeps the N HIGHEST-score members and drops the
    # rest — bounded resource use, oldest-first trim, single round-trip pair.
    pipe.zremrangebyrank(_INDEX_KEY, 0, -(_INDEX_MAX_SIZE + 1))
    pipe.execute()
    return job_id, False


def drop_dedup_mapping(req_hash: Optional[str]) -> None:
    """Remove the reqhash->job pointer so an identical request re-runs. Used when
    a requested post-process (R2 restoration) didn't actually run, so the cached
    baseline output must not be served under that key. The job record itself
    stays retrievable by id (mirrors find_existing's stale/failed -> drop)."""
    if req_hash:
        _client().delete(_hash_key(req_hash))


def get_job(job_id: str) -> Optional[dict[str, Any]]:
    job = _client().hgetall(_job_key(job_id))
    return job or None


def list_jobs(
    *, status: Optional[str] = None, limit: int = 50,
    cursor: Optional[float] = None,
) -> tuple[list[dict[str, Any]], Optional[float]]:
    """F1f: paginate jobs newest-first.

    `cursor` is an OPAQUE epoch-µs-or-INCR marker into the jobs:index zset —
    pass the prior page's `next_cursor` back verbatim. Under a status filter
    it points at the position pagination LEFT OFF in the zset, NOT at the
    timestamp of the bottom row (F1 LLM-Arena D7). `status` filters by
    Redis-stored status string. Returns (jobs, next_cursor) — next_cursor is
    None ONLY when the zset truly exhausted (refetch loop drained it), so a
    caller paging until next_cursor=None always sees every matching row.

    GC strategy: zset members are NOT auto-expired (sorted-set member expiry
    isn't a Redis primitive). The hard cap in `create_job` bounds growth to
    `_INDEX_MAX_SIZE` newest. On every read here, ANY iterated member whose
    `job:{id}` hash has TTL'd off (or been F1g-deleted) is zrem'd inline —
    lazy GC of stragglers without a global scan.
    """
    r = _client()

    limit = max(1, min(limit, 100))
    # Refetch until either `limit` matches accumulated OR the zset truly
    # exhausts (a fetched batch came back smaller than requested). Under a
    # status filter, fewer-than-limit matches inside the first window used to
    # silently terminate pagination with matches still beyond — F1 LLM-Arena
    # C2/O3. The loop is bounded by the zset size (worst case = full scan).
    out: list[dict[str, Any]] = []
    last_score: Optional[float] = None
    gc_count = 0
    max_arg = f"({cursor}" if cursor is not None else "+inf"
    # When a status filter is set we over-fetch to absorb the filter rejection
    # rate; when unfiltered the batch IS the page.
    batch_size = (limit * 3) if status else limit
    while True:
        members = r.zrevrangebyscore(
            _INDEX_KEY, max_arg, "-inf", start=0, num=batch_size, withscores=True,
        )
        if not members:
            # The zset under `max_arg` is empty — nothing more to page.
            break
        for member, score in members:
            last_score = score
            job = r.hgetall(_job_key(member))
            if not job:
                # F1g/TTL straggler — zrem inline so subsequent reads skip it.
                r.zrem(_INDEX_KEY, member)
                gc_count += 1
                continue
            if status and job.get("status") != status:
                continue
            out.append(job)
            if len(out) >= limit:
                break
        if len(out) >= limit:
            # Page filled; expose the cursor for next call.
            break
        if len(members) < batch_size:
            # Zset truly exhausted (we asked for batch_size, got fewer) —
            # no point looping. last_score may be None if no members at all.
            break
        # Advance the cursor past the last inspected score (exclusive bound).
        max_arg = f"({last_score}"
    if gc_count:
        # Observability: a positive count flags stale zset entries piling up
        # (e.g. heavy DELETE traffic or a TTL/GC mismatch). Cheap log line.
        import logging
        logging.getLogger(__name__).info(
            "list_jobs GC'd %d stale jobs:index members", gc_count,
        )
    # next_cursor is set whenever the page filled — meaning more matches MAY
    # exist past `last_score`. Caller polls until None to be sure.
    next_cursor = last_score if len(out) >= limit else None
    return out, next_cursor


def update_job(job_id: str, **fields: Any) -> None:
    """Write the given fields onto the job hash + bump its TTL.

    Guarded against zombie-hash resurrection (F1 LLM-Arena C3): if the hash
    was deleted (DELETE /jobs/{id} between this call and the worker's last
    update), HSET would otherwise CREATE a partial hash with only the new
    fields — no job_id, no status — which `_status_response` then 500s on.
    The EXISTS / HSET pair is non-atomic but the race window is microseconds;
    the worst case is a vanishingly-rare zombie that the entrypoint sweep
    catches on next boot.
    """
    r = _client()
    if not r.exists(_job_key(job_id)):
        return
    fields["updated_at"] = _now()
    r.hset(_job_key(job_id), mapping={k: ("" if v is None else v) for k, v in fields.items()})
    r.expire(_job_key(job_id), settings.result_ttl_seconds)


def delete_job(job_id: str) -> bool:
    """F1g: drop a job's Redis state and on-disk artifacts.

    IRREVERSIBLE by design (per [[feedback_reversible_writes]]): the mp4 /
    audio / poster files are unlinked with no soft-delete trash. A frontend
    should confirm before issuing DELETE.

    Concurrency: if the job is in status=processing the worker may still be
    mid-pipeline. Two interactions:
      (1) `update_job` (worker) is guarded with an EXISTS check, so it
          won't re-create the deleted hash with stage/progress fields.
      (2) The worker may still WRITE video_dir/{job_id}.mp4 after this
          delete returns — we include that path in the unconditional cleanup
          list, but a race where the worker writes AFTER the unlink leaves
          an orphan that the entrypoint sweep catches on next boot. We do
          NOT signal a worker cancel — that's out of round scope.

    NOT cleaned: per-avatar preview cache (data_dir/previews/) — it's keyed
    by avatar, not job, and survives across jobs that share the avatar.

    Returns True iff the job existed. The dedup pointer is dropped too so a
    subsequent identical request creates a fresh job rather than serving a
    404'd id. Disk cleanup is best-effort — missing files / mid-write races
    don't fail the call.
    """
    from pathlib import Path

    r = _client()
    job = r.hgetall(_job_key(job_id))
    if not job:
        return False

    pipe = r.pipeline()
    pipe.delete(_job_key(job_id))
    if job.get("req_hash"):
        pipe.delete(_hash_key(job["req_hash"]))
    pipe.zrem(_INDEX_KEY, job_id)
    pipe.execute()

    # Build candidates from the deterministic job_id path layout — NOT just
    # from the snapshot's `result_path` (F1 LLM-Arena CR-X2). The snapshot
    # is read BEFORE pipe.execute, so a worker that hadn't yet HSET'd
    # result_path leaves an orphan mp4 if we relied on it.
    candidates: list[Path] = [
        settings.video_dir / f"{job_id}.mp4",
        settings.audio_dir / f"{job_id}.wav",
        settings.audio_dir / f"{job_id}_padded.wav",
        settings.data_dir / "posters" / f"{job_id}.jpg",
    ]
    # If the worker recorded a custom result_path (defense-in-depth: today
    # it's always video_dir/{job_id}.mp4 above, but a future pipeline branch
    # could write elsewhere), only honour it when it resolves INSIDE the
    # configured video_dir — F1 LLM-Arena S5: prevent a tampered Redis value
    # from becoming an arbitrary-file-delete via DELETE /jobs/{id}.
    rp = job.get("result_path")
    if rp:
        try:
            rp_path = Path(rp).resolve(strict=False)
            video_root = settings.video_dir.resolve()
            if video_root in rp_path.parents and rp_path not in candidates:
                candidates.append(rp_path)
        except (OSError, ValueError):
            pass

    for p in candidates:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            # Swallowing OSError keeps DELETE 204 even if a file is mid-write
            # in another worker — the next entrypoint sweep will catch it.
            pass
    return True
