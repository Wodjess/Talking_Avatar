"""Pydantic request/response models (also drive the Swagger schema)."""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .config import settings


# Reject ASCII C0/C1 control chars (incl. \n \r \t NUL) in caller-supplied
# string fields — defense against log/JSON-stream poisoning and cross-tenant
# label spoofing on the public /testtask deploy (F1 LLM-Arena S2).
_CONTROL_CHAR_RE = __import__("re").compile(r"[\x00-\x1f\x7f]")


class JobStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    done = "done"
    failed = "failed"


class GenerateRequest(BaseModel):
    text: str = Field(
        ...,
        description="Text the avatar will speak.",
        examples=["Привет! Это говорящий аватар, синтезированный из текста."],
    )
    language: str = Field(
        default=settings.tts_language,
        description="TTS language pack: 'ru' or 'en'.",
    )
    voice: Optional[str] = Field(
        default=None,
        description="Speaker id for the chosen language (see GET /voices). "
        "Defaults to the language's recommended voice.",
        examples=["aidar"],
    )
    avatar_id: Optional[str] = Field(
        default=None,
        description="Avatar to use. Either a built-in name from GET /avatars "
        "or an id returned by POST /avatars (upload). Defaults to the built-in avatar.",
    )
    voice_sample: Optional[str] = Field(
        default=None,
        description="Optional reference-clip id from POST /voice-samples for voice "
        "cloning. Only supported when the active TTS engine is XTTS; when set it "
        "overrides `voice`. Ignored/rejected otherwise.",
    )
    title: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Optional friendly label for the job; surfaced back in the "
        "queue row so a user can tell two near-identical scripts apart (F1h). "
        "Trimmed and capped at 100 chars; null/empty means 'no title'. "
        "**Plain text only**: control characters and HTML/JS source are rejected "
        "at validation; the frontend MUST treat the value as text, not HTML. "
        "**NOT part of the dedup hash** — two identical scripts with different "
        "titles return the SAME `job_id` and the FIRST caller's title wins; "
        "subsequent callers see the original via GET /jobs/{id}.",
    )

    # F6 — per-job expression / motion overrides. Each is **Optional**: when
    # null (default), the worker uses the deployment's SADTALKER_* env defaults
    # (see app/config.py). When set, the override is captured into the job's
    # dedup hash AND persisted on the job record, so the worker reads the SAME
    # value the API priced into the cache key — no settings drift between
    # create-time and run-time.
    expression_scale: Optional[float] = Field(
        default=None,
        ge=0.5,
        le=2.5,
        description="SadTalker expression intensity. 1.0 = neutral, 1.3 = the "
        "deploy default (recovers R4's blink-zero regression), 2.0+ = highly "
        "exaggerated. Clamped at validation. Applies to `LIPSYNC_ENGINE=sadtalker` "
        "only; ignored under MuseTalk. **Enters the dedup hash** — the same text "
        "at two different intensities renders twice.",
    )
    idle_padding_sec: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=3.0,
        description="Seconds of silence prepended AND appended to the TTS audio "
        "before SadTalker animates. Higher = the avatar settles into longer idle "
        "framing at clip start/end (slack mouth, breathing) instead of snapping "
        "into speech. Capped at MAX_AUDIO_SECONDS/2 by the pipeline (R6 O6). "
        "Applies to SadTalker only — MuseTalk silence freezes the mouth. **Enters "
        "the dedup hash AND the rendered clip length**.",
    )
    still_mode: Optional[bool] = Field(
        default=None,
        description="When true, SadTalker animates the face with reduced head "
        "motion — useful for portrait avatars where the upper head / hair area "
        "stays static and large head swings produce visible boundary tears. "
        "Trades naturalism for a cleaner composite. SadTalker only. **Enters the "
        "dedup hash**.",
    )
    gaze_pass: Optional[Literal["off", "on"]] = Field(
        default=None,
        description="R7-gaze post-hoc pass. When 'on', a mediapipe-FaceMesh subprocess "
        "scans the final mp4 frames, finds each iris (refined-landmark FaceMesh), and "
        "applies a smoothed micro-shift (max ~3 px) so the eyes have natural saccades "
        "instead of staring straight. Skips silently with a log warning if the gaze "
        "venv / weights are missing. **Enters the dedup hash**.",
    )

    @field_validator("title")
    @classmethod
    def _validate_title(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        if _CONTROL_CHAR_RE.search(v):
            raise ValueError(
                "title must not contain control characters (\\x00-\\x1f, \\x7f)"
            )
        return v

    @field_validator("text")
    @classmethod
    def _validate_text(cls, v: str) -> str:
        v = v.strip()
        if len(v) < settings.min_text_length:
            raise ValueError("text must not be empty")
        if len(v) > settings.max_text_length:
            raise ValueError(
                f"text too long: {len(v)} > {settings.max_text_length} chars"
            )
        return v

    @field_validator("language")
    @classmethod
    def _validate_language(cls, v: str) -> str:
        v = v.lower().strip()
        if v not in {"ru", "en"}:
            raise ValueError("language must be 'ru' or 'en'")
        return v


class JobCreatedResponse(BaseModel):
    job_id: str
    status: JobStatus
    cached: bool = Field(
        description="True when an identical request was already submitted and "
        "this job_id points at the existing (in-progress or finished) result."
    )
    status_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    text: Optional[str] = None
    title: Optional[str] = Field(
        default=None,
        description="Friendly label echoed from the POST /jobs request (F1h).",
    )
    language: Optional[str] = None
    voice: Optional[str] = None
    avatar_id: Optional[str] = None
    duration_sec: Optional[float] = Field(
        default=None,
        description=(
            "Final mp4 wall time in seconds. Under SadTalker + IDLE_PADDING_SEC>0 "
            "(R6) this includes the leading + trailing silence padding (2× the "
            "padding env), so it is GREATER than the raw spoken-text duration."
        ),
    )
    progress: Optional[int] = Field(
        default=None,
        ge=0,
        le=100,
        description="Rough completion percentage 0-100 (F1e). Stage-driven, "
        "not a true monotonic %; refer to `stage` for the current step. "
        "**Null on `status=failed`** — frontends should gate on `status`, not "
        "`progress === 100`, to detect terminal-done (F1 LLM-Arena U4).",
    )
    stage: Optional[Literal[
        "queued", "tts", "padding", "lip_sync", "upscale", "gaze", "done", "failed",
    ]] = Field(
        default=None,
        description="Current pipeline stage. Superset of the TZ §11.4 vocabulary: "
        "`lip_sync` matches the TZ literal; `padding` and `upscale` are "
        "F1 extensions for SadTalker silence-padding (R6.c+d) and GFPGAN "
        "face restore (R2) respectively (no TZ analogue); `gaze` is the R7 "
        "post-hoc microsaccade polish stage (mediapipe FaceMesh), emitted "
        "between `upscale` and `done` when `gaze_pass=on`; `failed` is the "
        "terminal-failure marker absent from the TZ enum (F1e + F1 "
        "LLM-Arena U1).",
    )
    result_url: Optional[str] = Field(
        default=None, description="Set once status == done. GET to download the mp4."
    )
    poster_url: Optional[str] = Field(
        default=None,
        description="Set once status == done. JPEG of the mp4's first frame, "
        "for use as a <video> poster (F1d). Cached on the server after the "
        "first request; subsequent calls hit the cache.",
    )
    error: Optional[str] = None


class VoiceInfo(BaseModel):
    id: str
    language: str
    name: Optional[str] = Field(
        default=None,
        description="Human-readable label for the voice picker (F1b). "
        "e.g. 'Aidar' for the Silero ru-male default.",
    )
    gender: Optional[Literal["male", "female", "unknown"]] = Field(
        default=None,
        description="Drives the gender filter chip in the demo UI (F1b). "
        "`unknown` is returned when no authoritative source for the speaker's "
        "gender exists (e.g. Silero en placeholder voices).",
    )
    preview_audio_url: Optional[str] = Field(
        default=None,
        description="Reserved for a future voice-preview feature; **always "
        "null** in the current deploy. Tracked in the FRONTEND_ROADMAP as a "
        "F6 candidate — frontends MUST NOT depend on this being set.",
    )


class VoicesResponse(BaseModel):
    engine: str = Field(description="Active TTS engine these voices belong to.")
    supports_cloning: bool = Field(
        description="True if this engine accepts a voice_sample for cloning."
    )
    default_ru: str
    default_en: str
    voices: list[VoiceInfo]


class VoiceSampleUploadResponse(BaseModel):
    voice_sample: str
    duration_sec: float
    message: str = (
        "Reference clip uploaded. Pass this id as voice_sample when creating a "
        "job (requires TTS engine = xtts)."
    )


class AvatarInfo(BaseModel):
    id: str
    builtin: bool
    name: Optional[str] = Field(
        default=None,
        description="Human-readable label derived from the id (F1a). 'business_man.png' -> 'Business Man'.",
    )
    aspect_ratio: Optional[Literal[
        "portrait", "landscape", "square", "unknown",
    ]] = Field(
        default=None,
        description="Drives the avatar grid layout (F1a). `unknown` is the "
        "graceful-degradation value when ffprobe fails or isn't available — "
        "extends the TZ §11.1 literal set (portrait|landscape|square) so the "
        "demo grid can still render an avatar whose orientation can't be "
        "determined (F1 LLM-Arena U2).",
    )
    preview_url: Optional[str] = Field(
        default=None,
        description="Absolute URL to GET /avatars/{id}/preview — JPEG/PNG/WebP for image avatars, "
        "first-frame JPEG cache for video avatars (F1a).",
    )


class AvatarsResponse(BaseModel):
    default: str
    avatars: list[AvatarInfo]


class AvatarUploadResponse(BaseModel):
    avatar_id: str
    message: str = "Avatar uploaded. Pass this id as avatar_id when creating a job."


class JobsListResponse(BaseModel):
    """F1f: paginated, newest-first list of jobs visible to the (unauth) caller."""
    jobs: list[JobStatusResponse]
    next_cursor: Optional[str] = Field(
        default=None,
        description="Pass back as `cursor` to fetch the next page. Null means no more results.",
    )
