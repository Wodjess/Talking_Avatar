"""Idle-loop resolution (R1): turn a still portrait into a short driving video.

In ``AVATAR_MODE=video`` a still portrait is first animated into a brief idle
loop — subtle head sway + a blink — via LivePortrait, and MuseTalk then
lip-syncs onto that *moving* head ("talking person" instead of "talking photo").

Design:
  * The idle loop is generated once per (portrait, driver, params) and cached on
    the data volume, so the request path pays the cost at most once per avatar.
  * Avatars that are already videos, and ``AVATAR_MODE=image``, are pass-through.
  * Any failure (LivePortrait absent, generation error) degrades gracefully to
    the original still image — a round must never break the deployed baseline.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..catalog import IMAGE_EXTS, VIDEO_EXTS
from ..config import settings
from ..logging_conf import get_logger

log = get_logger(__name__)

# Bump to invalidate every cached idle loop (e.g. after changing driver/params).
_CACHE_VERSION = "v1"


def _cache_key(source: Path) -> str:
    """Stable key over the portrait bytes + the generation parameters, so a
    new driver/multiplier regenerates rather than serving a stale loop."""
    h = hashlib.sha256()
    h.update(source.read_bytes())
    h.update(str(settings.idle_driving_template).encode("utf-8"))
    h.update(f"{settings.idle_driving_multiplier}".encode("utf-8"))
    h.update(_CACHE_VERSION.encode("utf-8"))
    return h.hexdigest()[:16]


def resolve_driving_avatar(
    avatar_path: Path, avatar_mode: str | None = None, job_id: str | None = None
) -> Path:
    """Return the path MuseTalk should animate.

    Still image + video mode -> a cached/generated idle loop.
    Everything else (video avatar, image mode, any failure) -> ``avatar_path``.

    ``avatar_mode`` is passed explicitly by the pipeline from the job record (the
    mode the API hashed for dedup), so the worker can't desync from the API on a
    single-service restart. It falls back to ``settings.avatar_mode`` when None.
    """
    jlog = get_logger(__name__, job_id)
    avatar_path = Path(avatar_path)
    mode = (avatar_mode or settings.avatar_mode).lower()

    if mode != "video":
        return avatar_path
    if avatar_path.suffix.lower() in VIDEO_EXTS:
        return avatar_path  # already a moving avatar — nothing to animate
    if avatar_path.suffix.lower() not in IMAGE_EXTS:
        return avatar_path

    # Everything below can touch the filesystem / spawn LivePortrait. Per the
    # module contract, ANY failure here degrades to the still image so a round
    # never breaks the deployed baseline — hence the broad guard starts now,
    # before the cache dir / hashing / stat calls.
    try:
        settings.idle_dir.mkdir(parents=True, exist_ok=True)
        cached = settings.idle_dir / f"{_cache_key(avatar_path)}.mp4"
        if cached.exists() and cached.stat().st_size > 0:
            jlog.info("idle: cache hit %s", cached.name)
            return cached

        from .liveportrait import LivePortraitDriver

        driver = LivePortraitDriver()
        if not driver.available():
            jlog.warning("idle: LivePortrait unavailable -> using still image")
            return avatar_path

        # Publish atomically: generate to a temp file, then rename, so a crash
        # mid-generation can't leave a truncated clip that looks like a cache hit.
        tmp = cached.with_suffix(".tmp.mp4")
        tmp.unlink(missing_ok=True)
        driver.animate(source_image=avatar_path, out_path=tmp, job_id=job_id)
        if not tmp.exists() or tmp.stat().st_size == 0:
            raise RuntimeError("LivePortrait produced no idle clip")
        tmp.replace(cached)
        jlog.info("idle: generated %s", cached.name)
        return cached
    except Exception:
        jlog.exception("idle: generation failed -> falling back to still image")
        return avatar_path
