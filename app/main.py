"""FastAPI application — the public API and Swagger surface.

The API is intentionally light: it validates input, enqueues a Celery job and
reports status / serves results. No ML runs in this process.
"""
from __future__ import annotations

import subprocess
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import catalog, jobs
from .config import settings
from .logging_conf import get_logger, setup_logging
from .schemas import (
    AvatarInfo,
    AvatarsResponse,
    AvatarUploadResponse,
    GenerateRequest,
    JobCreatedResponse,
    JobsListResponse,
    JobStatus,
    JobStatusResponse,
    VoiceInfo,
    VoiceSampleUploadResponse,
    VoicesResponse,
)
from .tasks import generate_video

setup_logging()
log = get_logger("api")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
# Reference clips for cloning are short; cap them well below the avatar limit.
MAX_VOICE_SAMPLE_BYTES = 10 * 1024 * 1024


def _probe_audio_seconds(path: Path) -> float:
    """Duration (s) of an audio/video file via ffprobe. Raises on a non-media
    file (so a bogus upload is rejected at the boundary, not on job #1).

    The probe is bounded — ffprobe parses attacker-supplied bytes on an
    unauthenticated endpoint, so cap how much it reads (-probesize/-analyzeduration)
    and wall-clock (timeout) to blunt a crafted-media hang / over-read.
    """
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-probesize", "5M", "-analyzeduration", "5M",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            capture_output=True, text=True, timeout=15,
        )
    except subprocess.TimeoutExpired as e:
        raise ValueError("audio probe timed out") from e
    if out.returncode != 0:
        raise ValueError("not a decodable audio file")
    try:
        return float(out.stdout.strip())
    except ValueError as e:
        raise ValueError("could not determine audio duration") from e


_FORWARDED_PREFIX_RE = __import__("re").compile(r"^/?[A-Za-z0-9_./-]{0,128}$")


class ForwardedPrefixMiddleware:
    """Honour X-Forwarded-Prefix so the app works under an nginx subpath
    (e.g. /testtask) — Swagger, openapi.json and url_for() get the right prefix.
    Direct access (no header) is unaffected, so the SSH-tunnel flow still works.

    Hardened (F1 LLM-Arena S10): the header is reflected into every
    `url_for(...)` response (preview_url, poster_url, result_url, status_url).
    `/testtask` is reachable directly from the public internet per the deploy
    notes, so an attacker can send `X-Forwarded-Prefix: /evil` and have all
    URLs in a response point at `/evil/...`. We constrain the accepted value
    to a small safe alphabet (`[A-Za-z0-9_./-]`, max 128 chars) and — when
    `settings.public_path_prefix` is set — require the incoming prefix to
    match it exactly. Anything else is ignored (no FATAL — drop silently so
    legitimate direct access keeps working).
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            for k, v in scope["headers"]:
                if k == b"x-forwarded-prefix":
                    try:
                        prefix = v.decode("latin1").rstrip("/")
                    except UnicodeError:
                        prefix = ""
                    if not prefix or not _FORWARDED_PREFIX_RE.match(prefix):
                        break
                    if settings.public_path_prefix:
                        expected = "/" + settings.public_path_prefix.strip("/")
                        if prefix != expected:
                            break
                    scope["root_path"] = prefix
                    break
        await self.app(scope, receive, send)


def _resolved_engines() -> dict:
    """The four engine fields after REALISM_PRESET resolution + the preset that
    drove them + the R5/R6 SadTalker knobs + F1 surface-availability flags.
    Drives both the boot log and the /health response so an operator can
    self-verify a deploy without spelunking docker logs. Mirrors the
    worker-entrypoint `resolved engines:` echo."""
    import shutil

    return {
        "avatar_mode": (settings.avatar_mode or "image").lower(),
        "upscale": (settings.upscale or "off").lower(),
        "tts_engine": (settings.tts_engine or "silero").lower(),
        "lipsync_engine": (settings.lipsync_engine or "musetalk").lower(),
        "realism_preset": settings.realism_preset or "",
        "sadtalker_expression_scale": float(settings.sadtalker_expression_scale),
        # R6.a: path string (empty = off). We surface the EXISTENCE flag too so
        # a reviewer can confirm the file is actually provisioned at the path —
        # without spelunking inside the container.
        "sadtalker_ref_eyeblink": settings.sadtalker_ref_eyeblink or "",
        "sadtalker_ref_eyeblink_exists": bool(
            settings.sadtalker_ref_eyeblink
            and Path(settings.sadtalker_ref_eyeblink).exists()
        ),
        # R6.c+d: clamped at API boundary (Field ge=0, le=3); worker re-clamps.
        "idle_padding_sec": float(settings.idle_padding_sec),
        # R7-gaze: post-hoc microsaccade pass. Reports BOTH the deploy default
        # AND whether the venv script is actually on disk — a misconfig (env=on
        # but venv missing) shows up here as `gaze_pass=on / gaze_venv_exists=
        # false`, so an operator catches the gap from /health alone instead of
        # waiting for the first warning in worker logs.
        "gaze_pass": (settings.gaze_pass or "off").lower(),
        "gaze_venv_exists": Path(settings.gaze_venv_python).exists(),
        # F1 LLM-Arena O9+PR-X1: surface F1 endpoint dependencies on /health so
        # an operator can confirm preview/poster extraction will succeed before
        # a user hits the broken endpoint. `ffmpeg_available` covers the
        # api-side dependency that F1 introduced; the two dir flags catch a
        # botched deploy where the writable data volume mount didn't include
        # F1's new cache subdirs.
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "previews_dir_exists": (settings.data_dir / "previews").is_dir(),
        "posters_dir_exists": (settings.data_dir / "posters").is_dir(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    # Mirror the worker-entrypoint `resolved engines:` log so `docker compose
    # logs api` answers the same "is my preset live?" question as the worker.
    eng = _resolved_engines()
    log.info(
        "API ready. AVATAR_MODE=%s UPSCALE=%s TTS_ENGINE=%s LIPSYNC_ENGINE=%s "
        "SADTALKER_EXPRESSION_SCALE=%s SADTALKER_REF_EYEBLINK=%s "
        "IDLE_PADDING_SEC=%s GAZE_PASS=%s (REALISM_PRESET=%r) device=%s",
        eng["avatar_mode"], eng["upscale"], eng["tts_engine"], eng["lipsync_engine"],
        eng["sadtalker_expression_scale"],
        eng["sadtalker_ref_eyeblink"] or "off",
        eng["idle_padding_sec"], eng["gaze_pass"],
        eng["realism_preset"], settings.device,
    )
    yield


def _openapi_servers():
    if not settings.public_path_prefix:
        return None
    prefix = "/" + settings.public_path_prefix.strip("/")
    return [
        {"url": prefix, "description": "via reverse proxy"},
        {"url": "/", "description": "direct access"},
    ]


app = FastAPI(
    title="Talking Avatar API",
    version="0.1.0",
    description=(
        "Text -> speech (Silero or Coqui XTTS v2 TTS) -> lip-synced avatar video "
        "(MuseTalk mouth-only, or SadTalker full-head animation — see "
        "`LIPSYNC_ENGINE`).\n\n"
        "Submit text to **POST /jobs**, poll **GET /jobs/{id}**, then download the "
        "mp4 from **GET /jobs/{id}/video**. Generation runs in the background.\n\n"
        "Under `LIPSYNC_ENGINE=sadtalker`, `IDLE_PADDING_SEC` (R6) prepends/appends "
        "N seconds of silence to the TTS audio so the avatar settles into idle "
        "motion rather than snapping in and out of speech — `duration_sec` on the "
        "job reflects this padded wall time, not the raw spoken-text duration.\n\n"
        "_Note: the XTTS engine is under the Coqui Public Model Licence "
        "(non-commercial) — fine for this demo, not for production use._"
    ),
    servers=_openapi_servers(),
    lifespan=lifespan,
)
app.add_middleware(ForwardedPrefixMiddleware)


# F-FU follow-up: serve the SPA at /ui. When deployed behind a reverse proxy
# with PUBLIC_PATH_PREFIX set (e.g. "/avatar"), the public URL becomes
# `https://<host>/avatar/ui/`. The static dir is bind-mounted by docker-compose
# so a fresh `dist/` from the host (vite build with the matching `base:`) is
# live without rebuilding the image.
#
# We avoid `app.mount(StaticFiles)` here because ForwardedPrefixMiddleware sets
# `scope["root_path"]` per request, and Starlette's Mount path_regex matching
# under a runtime root_path doesn't pick up the inner sub-app cleanly (returns
# 404 even though scope["path"] == "/ui/" matches). Explicit @app.get routes
# work because they bypass the Mount/root_path interaction entirely.
_UI_DIR = Path("/app/static/ui")
if _UI_DIR.is_dir():
    @app.get("/ui/", include_in_schema=False)
    def _ui_index():
        return FileResponse(_UI_DIR / "index.html")

    @app.get("/ui", include_in_schema=False)
    def _ui_index_no_slash():
        return RedirectResponse(url="/ui/")

    @app.get("/ui/{path:path}", include_in_schema=False)
    def _ui_path(path: str):
        # Resolve under _UI_DIR and reject any traversal that escapes it.
        candidate = (_UI_DIR / path).resolve()
        try:
            candidate.relative_to(_UI_DIR.resolve())
        except ValueError:
            raise HTTPException(status_code=404, detail="not found")
        if not candidate.is_file():
            # SPA history-API fallback — unknown paths render index.html so
            # client-side routing can take over if/when it lands.
            return FileResponse(_UI_DIR / "index.html")
        return FileResponse(candidate)

    log.info("ui served at /ui from %s", _UI_DIR)


def _status_response(request: Request, job: dict) -> JobStatusResponse:
    result_url = None
    poster_url = None
    if job.get("status") == JobStatus.done.value:
        result_url = str(request.url_for("get_video", job_id=job["job_id"]))
        poster_url = str(request.url_for("get_poster", job_id=job["job_id"]))
    # F1e: progress/stage are optional — a pre-F1e job hash won't have them,
    # so a frontend safely treats null as "no signal yet". F1 LLM-Arena C7:
    # a malformed value (uncoercible string from a tampered Redis hash) drops
    # to None with a WARN log so the corruption is observable rather than
    # silently absorbed.
    raw_progress = job.get("progress")
    if raw_progress in (None, ""):
        progress = None
    else:
        try:
            progress = int(raw_progress)
        except (TypeError, ValueError):
            log.warning(
                "job %s has malformed progress %r — surfacing as null",
                job.get("job_id"), raw_progress,
            )
            progress = None
    return JobStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        created_at=job.get("created_at"),
        updated_at=job.get("updated_at"),
        text=job.get("text"),
        title=job.get("title") or None,
        language=job.get("language"),
        voice=job.get("voice"),
        avatar_id=job.get("avatar_id") or None,
        duration_sec=float(job["duration_sec"]) if job.get("duration_sec") else None,
        progress=progress,
        stage=job.get("stage") or None,
        result_url=result_url,
        poster_url=poster_url,
        error=job.get("error") or None,
    )


@app.get("/health", tags=["meta"])
def health() -> dict:
    # Surface the resolved engine fields + preset so a reviewer/operator can
    # confirm a `REALISM_PRESET=max` deploy actually flipped the four engines
    # without needing `docker compose logs`. The four engines are the
    # authoritative resolved state; `realism_preset` is shown as-was-input.
    return {"status": "ok", "engines": _resolved_engines()}


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/voices", response_model=VoicesResponse, tags=["catalog"])
def list_voices() -> VoicesResponse:
    # Voices are per-engine; report the ACTIVE engine's catalog so a caller sees
    # the ids that will actually validate against the current deploy.
    engine = (settings.tts_engine or "silero").lower()
    by_lang = catalog.VOICES_BY_ENGINE.get(engine, catalog.SILERO_VOICES)
    defaults = catalog.DEFAULT_VOICE_BY_ENGINE.get(engine, catalog.SILERO_DEFAULT)
    voices = []
    for lang, ids in by_lang.items():
        for v in ids:
            name, gender = catalog.voice_display(v)
            voices.append(VoiceInfo(id=v, language=lang, name=name, gender=gender))
    return VoicesResponse(
        engine=engine,
        supports_cloning=catalog.engine_supports_cloning(engine),
        default_ru=defaults["ru"],
        default_en=defaults["en"],
        voices=voices,
    )


def _avatar_info(avatar_id: str, builtin: bool, request: Request) -> AvatarInfo:
    """Build an AvatarInfo with the F1a metadata (name, aspect_ratio, preview_url).

    Errors degrade to None for the cosmetic fields so the avatar still shows
    up in the grid even if probing fails (e.g. a corrupt upload). F1 LLM-Arena
    U12: defer setting preview_url until resolve_avatar succeeds — otherwise a
    list-time miss emits a preview_url pointing at an endpoint that 404s."""
    info = AvatarInfo(
        id=avatar_id,
        builtin=builtin,
        name=catalog.display_name_for(avatar_id),
    )
    try:
        path = catalog.resolve_avatar(avatar_id)
        info.aspect_ratio = catalog.aspect_ratio_for(str(path))
        info.preview_url = str(
            request.url_for("get_avatar_preview", avatar_id=avatar_id)
        )
    except catalog.CatalogError:
        info.aspect_ratio = "unknown"
    return info


@app.get("/avatars", response_model=AvatarsResponse, tags=["catalog"])
def list_avatars(request: Request) -> AvatarsResponse:
    builtins = catalog.list_builtin_avatars()
    # Filter uploads by the same media-extension allowlist `list_builtin_avatars`
    # uses, so a stray `.gitkeep` or housekeeping file doesn't surface as an
    # unresolvable avatar with a 404 preview_url (F1 LLM-Arena U12 side).
    uploads = sorted(
        p.name for p in settings.upload_dir.glob("*")
        if p.is_file() and p.suffix.lower() in catalog.MEDIA_EXTS
    )
    avatars = [_avatar_info(n, True, request) for n in builtins]
    avatars += [_avatar_info(n, False, request) for n in uploads]
    return AvatarsResponse(default=settings.default_avatar, avatars=avatars)


def _safe_stderr(s: str) -> str:
    """Sanitise subprocess stderr before it lands in a log record (F1 LLM-Arena
    S3+S4). ffmpeg / ffprobe echo attacker-controlled bytes from media metadata
    on parse errors; unicode_escape keeps the value readable while neutralising
    newlines / ANSI / control bytes that would split log records."""
    return (s or "").strip().encode("unicode_escape").decode("ascii")[:500]


def _extract_first_frame(in_path: Path, cache: Path) -> None:
    """Atomic ffmpeg first-frame extract → `cache`. Writes to a sibling
    `.tmp.<uuid>` then `os.replace`s so a concurrent reader can't observe a
    half-written JPEG (F1 LLM-Arena S7). Caller raises HTTPException on
    failure."""
    import os
    import uuid as _uuid

    tmp = cache.parent / f".{cache.name}.{_uuid.uuid4().hex}.tmp"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", "0", "-i", str(in_path),
                "-frames:v", "1", "-an", "-f", "image2", str(tmp),
            ],
            check=True, capture_output=True, text=True, timeout=15,
        )
        if not tmp.exists() or tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            raise HTTPException(500, "frame extraction produced no file")
        os.replace(tmp, cache)
    except subprocess.TimeoutExpired as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(500, "frame extraction timed out") from e
    except subprocess.CalledProcessError as e:
        tmp.unlink(missing_ok=True)
        log.warning("ffmpeg frame extract failed: %s", _safe_stderr(e.stderr))
        raise HTTPException(500, "frame extraction failed") from e


@app.get(
    "/avatars/{avatar_id}/preview",
    name="get_avatar_preview",
    tags=["catalog"],
    responses={200: {"content": {"image/*": {}}}, 404: {}, 415: {}, 500: {}},
)
def get_avatar_preview(avatar_id: str) -> FileResponse:
    """F1a: serve a still preview for the avatar grid.

    Images are returned directly (inline Content-Disposition). Videos go
    through a one-shot ffmpeg first-frame extraction whose result is cached
    to disk in `data_dir/previews/{avatar_id}.jpg` so subsequent requests hit
    a JPEG, not the source mp4. The cache key is the FULL filename (extension
    included) so `intro.mp4` and `intro.mov` can't collide on a shared `.jpg`
    (F1 LLM-Arena C4); the atomic temp→rename write avoids partial-JPEG races
    under concurrent first hits (F1 LLM-Arena S7). Generic error messages here
    avoid reflecting attacker-supplied path bytes back to the caller (S9 — the
    full diagnostic lands in the log).
    """
    try:
        catalog.resolve_avatar(avatar_id)  # path-traversal-safe, 404 on miss.
    except catalog.CatalogError:
        raise HTTPException(404, "unknown avatar")
    path = catalog.resolve_avatar(avatar_id)

    suffix = path.suffix.lower()
    headers = {"Content-Disposition": "inline"}
    if suffix in catalog.IMAGE_EXTS:
        media = catalog.PREVIEW_IMAGE_MEDIA.get(suffix, "application/octet-stream")
        return FileResponse(path, media_type=media, headers=headers)
    if suffix in catalog.VIDEO_EXTS:
        cache_dir = settings.data_dir / "previews"
        cache_dir.mkdir(parents=True, exist_ok=True)
        # C4: use FULL filename (incl. extension) so {avatar_id}.mp4 vs .mov
        # can't share `intro.jpg`. Built-ins are stable; uploads use uuid4
        # hex which already makes the basename unique.
        cache = cache_dir / f"{avatar_id}.jpg"
        if not cache.exists():
            _extract_first_frame(path, cache)
        return FileResponse(cache, media_type="image/jpeg", headers=headers)
    raise HTTPException(415, "unsupported avatar media type")


@app.post("/avatars", response_model=AvatarUploadResponse, tags=["catalog"])
async def upload_avatar(file: UploadFile = File(...)) -> AvatarUploadResponse:
    if not file.filename or not catalog.is_allowed_upload(file.filename):
        raise HTTPException(422, "unsupported file type (allowed: jpg/png/webp/mp4/mov/webm)")
    ext = Path(file.filename).suffix.lower()
    avatar_id = f"{uuid.uuid4().hex}{ext}"
    dest = settings.upload_dir / avatar_id

    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"file too large (> {MAX_UPLOAD_BYTES} bytes)")
            out.write(chunk)
    log.info("uploaded avatar %s (%d bytes)", avatar_id, size)
    return AvatarUploadResponse(avatar_id=avatar_id)


@app.delete(
    "/avatars/{avatar_id}",
    status_code=204,
    tags=["catalog"],
    responses={
        204: {"description": "deleted (soft — file moved to upload .trash)"},
        404: {"description": "unknown avatar id"},
        422: {"description": "avatar is built-in and cannot be deleted"},
    },
)
def delete_avatar(avatar_id: str) -> Response:
    """F7: remove an uploaded avatar from the public catalog.

    The file is **soft-deleted** — moved to `upload_dir/.trash/{stamp}_{name}`
    on the same filesystem (atomic rename), per [[feedback_reversible_writes]].
    A misclick is recoverable by `mv .trash/<file> uploads/` on the box.

    Built-in (seeded) avatars are protected (422). Jobs that already reference
    this avatar keep working from their existing `result_path`; only NEW jobs
    are affected. The cached preview JPEG (video avatars only) is dropped
    best-effort so a future upload reusing the basename can't surface a stale
    poster.
    """
    try:
        trashed = catalog.delete_uploaded_avatar(avatar_id)
    except catalog.BuiltinAvatarDeleteError as e:
        raise HTTPException(422, str(e))
    except catalog.CatalogError:
        raise HTTPException(404, f"unknown avatar_id '{avatar_id}'")

    # Best-effort: drop the cached video first-frame poster. Re-uploading the
    # same basename would otherwise inherit a stale jpg. unlink missing_ok=True
    # makes this a no-op for image avatars (no cache file existed).
    name = Path(avatar_id).name
    preview_cache = settings.data_dir / "previews" / f"{name}.jpg"
    try:
        preview_cache.unlink(missing_ok=True)
    except OSError as e:
        log.warning("preview cache unlink failed for %s: %s", name, e)

    log.info("deleted avatar %s -> %s", name, trashed)
    return Response(status_code=204)


@app.post("/voice-samples", response_model=VoiceSampleUploadResponse, tags=["catalog"])
async def upload_voice_sample(file: UploadFile = File(...)) -> VoiceSampleUploadResponse:
    """Upload a short reference clip for XTTS voice cloning (R3).

    Validates format + duration so a bad clip is rejected here rather than
    failing a job. The returned id is passed as `voice_sample` to POST /jobs.
    """
    if not file.filename or not catalog.is_allowed_voice_sample(file.filename):
        raise HTTPException(422, "unsupported file type (allowed: wav/mp3/m4a/ogg/flac)")
    ext = Path(file.filename).suffix.lower()
    sample_id = f"{uuid.uuid4().hex}{ext}"
    settings.voice_samples_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.voice_samples_dir / sample_id

    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_VOICE_SAMPLE_BYTES:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"file too large (> {MAX_VOICE_SAMPLE_BYTES} bytes)")
            out.write(chunk)

    try:
        duration = await run_in_threadpool(_probe_audio_seconds, dest)
    except ValueError as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, f"invalid audio file: {e}")
    lo, hi = settings.voice_clone_min_seconds, settings.voice_clone_max_seconds
    if not (lo <= duration <= hi):
        dest.unlink(missing_ok=True)
        raise HTTPException(
            422, f"clip must be {lo:.0f}-{hi:.0f}s for cloning (got {duration:.1f}s)"
        )

    log.info("uploaded voice sample %s (%d bytes, %.1fs)", sample_id, size, duration)
    return VoiceSampleUploadResponse(voice_sample=sample_id, duration_sec=round(duration, 2))


@app.post("/jobs", response_model=JobCreatedResponse, tags=["jobs"])
def create_job(req: GenerateRequest, request: Request) -> JobCreatedResponse:
    engine = (settings.tts_engine or "silero").lower()
    # Validate voice/avatar/voice_sample against the ACTIVE engine before
    # enqueueing so bad input fails fast.
    try:
        voice = catalog.resolve_voice(engine, req.language, req.voice)
        catalog.resolve_avatar(req.avatar_id)
        if req.voice_sample:
            if not catalog.engine_supports_cloning(engine):
                raise HTTPException(
                    422, f"voice cloning is not supported by the active TTS engine "
                    f"'{engine}' (requires xtts)"
                )
            catalog.resolve_voice_sample(req.voice_sample)
    except catalog.CatalogError as e:
        raise HTTPException(422, str(e))

    job_id, cached = jobs.create_job(
        text=req.text,
        language=req.language,
        voice=voice,
        avatar_id=req.avatar_id or "",
        voice_sample=req.voice_sample or "",
        title=req.title or "",
        expression_scale=req.expression_scale,
        idle_padding_sec=req.idle_padding_sec,
        still_mode=req.still_mode,
        gaze_pass=req.gaze_pass,
    )
    if not cached:
        generate_video.delay(job_id)
        log.info("enqueued job %s", job_id)
    else:
        log.info("dedup hit -> existing job %s", job_id)

    job = jobs.get_job(job_id)
    # On a concurrent dedup race the winner may not have written the hash yet.
    status = job["status"] if job else JobStatus.queued.value
    return JobCreatedResponse(
        job_id=job_id,
        status=status,
        cached=cached,
        status_url=str(request.url_for("get_job", job_id=job_id)),
    )


def _list_view(request: Request, job: dict) -> JobStatusResponse:
    """List-endpoint projection of a job hash. F1 LLM-Arena S1 minimum:
    DROP the `text` and `title` fields here so an unauth caller hitting GET
    /jobs can't enumerate every user's prompt + label across tenants on the
    public /testtask deploy. The full record is still available via GET
    /jobs/{id} for callers that hold the (random uuid) id."""
    view = _status_response(request, job)
    # Pydantic's model_copy lets us emit a list-row variant without redefining
    # a parallel schema; the list view is documented in OpenAPI as a
    # JobStatusResponse with text/title scrubbed at the boundary.
    return view.model_copy(update={"text": None, "title": None})


@app.get(
    "/jobs",
    response_model=JobsListResponse,
    tags=["jobs"],
    responses={422: {}},
)
def list_jobs_endpoint(
    request: Request,
    status: Optional[JobStatus] = None,
    limit: int = 50,
    cursor: Optional[str] = None,
) -> JobsListResponse:
    """F1f: newest-first paginated job list.

    The cursor is OPAQUE — pass back the `next_cursor` from the prior page to
    fetch the next; do NOT parse or construct one yourself, the wire format
    is implementation-defined and may change without notice (F1 LLM-Arena U10).
    `status` accepts the same enum values as JobStatusResponse; omit to get
    all statuses (queued / processing / done / failed).

    Privacy note (F1 LLM-Arena S1): `text` and `title` are SCRUBBED from list
    rows because /testtask is currently unauth and anyone could enumerate
    other callers' prompts. Fetch GET /jobs/{id} (uuid-guarded) for the full
    record.
    """
    cursor_score: Optional[float] = None
    if cursor is not None:
        # `is not None` (not `if cursor:`) so '' / '0' / '0.0' parse the
        # same as any other value — F1 LLM-Arena CR-X1.
        try:
            cursor_score = float(cursor)
        except ValueError:
            raise HTTPException(422, "invalid cursor")
        import math
        if not math.isfinite(cursor_score):
            # nan / inf / -inf parse fine but break Redis ZREVRANGEBYSCORE
            # (F1 LLM-Arena C5+S8). Reject loudly with 422 instead of 500.
            raise HTTPException(422, "invalid cursor")
    if limit < 1 or limit > 100:
        raise HTTPException(422, "limit must be in [1, 100]")
    status_str = status.value if status is not None else None
    jobs_, next_score = jobs.list_jobs(
        status=status_str, limit=limit, cursor=cursor_score,
    )
    return JobsListResponse(
        jobs=[_list_view(request, j) for j in jobs_],
        next_cursor=str(next_score) if next_score is not None else None,
    )


@app.get("/jobs/{job_id}", response_model=JobStatusResponse, name="get_job", tags=["jobs"])
def get_job(job_id: str, request: Request) -> JobStatusResponse:
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return _status_response(request, job)


@app.delete(
    "/jobs/{job_id}",
    status_code=204,
    tags=["jobs"],
    responses={204: {"description": "deleted"}, 404: {"description": "job not found"}},
)
def delete_job(job_id: str) -> Response:
    """F1g: remove the job's Redis state + on-disk artifacts (mp4, poster, audio).

    The dedup pointer is dropped, so a subsequent identical request creates a
    fresh job. 404 when the id is unknown.

    **IRREVERSIBLE** by design (per [[feedback_reversible_writes]]). Frontend
    should confirm before issuing. Concurrency caveat: if the job is in
    status=processing the worker may briefly continue and write an mp4 after
    the unlink — entrypoint sweep catches it. We do NOT signal worker cancel.
    """
    if not jobs.delete_job(job_id):
        raise HTTPException(404, "job not found")
    return Response(status_code=204)


@app.get("/jobs/{job_id}/video", name="get_video", tags=["jobs"])
def get_video(job_id: str) -> FileResponse:
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    if job.get("status") != JobStatus.done.value:
        raise HTTPException(409, f"job not ready (status={job.get('status')})")
    path = Path(job.get("result_path", ""))
    if not path.exists():
        raise HTTPException(410, "result file no longer available")
    # F1c: serve INLINE so an HTML <video src="..."> tag actually plays the
    # clip rather than triggering a browser download. Starlette's FileResponse
    # implements HTTP Range automatically (Accept-Ranges + 206 Partial Content),
    # so the browser player can seek without us hand-rolling byte handling.
    # The filename is still surfaced for an explicit "Save as" — but we choose
    # `inline` over `attachment` (FileResponse's default when filename is set).
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={
            "Content-Disposition": f'inline; filename="{job_id}.mp4"',
            "Accept-Ranges": "bytes",
        },
    )


@app.get(
    "/jobs/{job_id}/poster",
    name="get_poster",
    tags=["jobs"],
    responses={
        200: {"content": {"image/jpeg": {}}},
        404: {}, 409: {}, 410: {}, 500: {},
    },
)
def get_poster(job_id: str) -> FileResponse:
    """F1d: serve a JPEG of the mp4's first frame, suitable as a `<video poster>`.

    Cached on disk under `data_dir/posters/{job_id}.jpg` so repeat hits skip
    the ffmpeg call. The cache lives in the same data volume as the mp4 — a
    `DELETE /jobs/{id}` (F1g) does best-effort drop of both, and the
    entrypoint sweep mtime-aged files on next boot.
    """
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    if job.get("status") != JobStatus.done.value:
        raise HTTPException(409, f"job not ready (status={job.get('status')})")
    mp4 = Path(job.get("result_path", ""))
    if not mp4.exists():
        raise HTTPException(410, "result file no longer available")

    poster_dir = settings.data_dir / "posters"
    poster_dir.mkdir(parents=True, exist_ok=True)
    cache = poster_dir / f"{job_id}.jpg"
    if not cache.exists():
        _extract_first_frame(mp4, cache)
    return FileResponse(
        cache, media_type="image/jpeg",
        headers={"Content-Disposition": "inline"},
    )
