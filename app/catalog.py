"""Voice and avatar catalogs + resolution/validation helpers."""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .config import settings

# Silero hub package per language (the "speaker" arg of torch.hub silero_tts).
SILERO_PACKAGE = {"ru": "v4_ru", "en": "v3_en"}

# Curated Silero speakers (Silero ships more for en; we surface a few).
SILERO_VOICES: dict[str, list[str]] = {
    "ru": ["aidar", "baya", "kseniya", "xenia", "eugene"],
    "en": ["en_0", "en_1", "en_2", "en_10", "en_50"],
}
SILERO_DEFAULT = {"ru": "aidar", "en": "en_0"}

# Curated XTTS v2 built-in studio speakers. XTTS speakers are MULTILINGUAL (the
# same embedding drives any supported language), so ru and en list the same set;
# the language arg selects pronunciation. Cloning bypasses this list entirely.
# These names must match keys in the model's speakers_xtts.pth (verified on box
# via `xtts_infer.py --list-speakers`).
XTTS_SPEAKERS_ALL = [
    "Claribel Dervla", "Daisy Studious", "Gracie Wise", "Alison Dietlinde",
    "Ana Florence", "Andrew Chipper", "Damien Black", "Viktor Eka",
    "Tammie Ema", "Sofia Hellen",
]
XTTS_VOICES: dict[str, list[str]] = {"ru": XTTS_SPEAKERS_ALL, "en": XTTS_SPEAKERS_ALL}
XTTS_DEFAULT = {"ru": "Claribel Dervla", "en": "Claribel Dervla"}

# Engine registry: per-engine voice catalog + default + cloning capability. The
# active engine (settings.tts_engine) is the single switch the API/dedup key off.
VOICES_BY_ENGINE: dict[str, dict[str, list[str]]] = {
    "silero": SILERO_VOICES,
    "xtts": XTTS_VOICES,
}
DEFAULT_VOICE_BY_ENGINE: dict[str, dict[str, str]] = {
    "silero": SILERO_DEFAULT,
    "xtts": XTTS_DEFAULT,
}
ENGINE_SUPPORTS_CLONING = {"silero": False, "xtts": True}
TTS_ENGINES = set(VOICES_BY_ENGINE)

# Back-compat aliases (default engine = silero) for any caller still using the
# pre-R3 flat names. New code routes through the *_BY_ENGINE maps above.
VOICES = SILERO_VOICES
DEFAULT_VOICE = SILERO_DEFAULT

# Reference-clip formats accepted for XTTS voice cloning (R3). torchaudio/soundfile
# decode all of these; ffprobe validates duration at upload time.
VOICE_SAMPLE_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}

# Single source of truth for accepted avatar media types. The gate (uploads /
# built-ins) and every downstream consumer (idle resolver, MuseTalk even-dim
# guard) key off THESE sets, so widening support means editing one place.
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS

# Back-compat aliases used within this module.
_IMAGE_EXTS = IMAGE_EXTS
_MEDIA_EXTS = MEDIA_EXTS


class CatalogError(ValueError):
    """Raised on an unknown voice/avatar — surfaced as HTTP 422/404."""


def resolve_voice(engine: str, language: str, voice: Optional[str]) -> str:
    """Validate/resolve a speaker id for the active TTS engine + language.

    With XTTS voice cloning the speaker is irrelevant (the reference clip drives
    the voice), but we still resolve to the engine default so the persisted /
    hashed value is well-defined.
    """
    engine = (engine or "silero").lower()
    voices = VOICES_BY_ENGINE.get(engine)
    defaults = DEFAULT_VOICE_BY_ENGINE.get(engine)
    if voices is None or defaults is None:
        raise CatalogError(f"unknown TTS engine '{engine}'")
    if voice is None:
        return defaults[language]
    if voice not in voices.get(language, []):
        raise CatalogError(
            f"unknown voice '{voice}' for engine '{engine}' language '{language}'"
        )
    return voice


def engine_supports_cloning(engine: str) -> bool:
    return ENGINE_SUPPORTS_CLONING.get((engine or "silero").lower(), False)


def is_allowed_voice_sample(filename: str) -> bool:
    return Path(filename).suffix.lower() in VOICE_SAMPLE_EXTS


def resolve_voice_sample(sample_id: Optional[str]) -> Optional[Path]:
    """Map a voice_sample id to an uploaded reference clip on disk (or None).

    Path-traversal safe (only the basename is honoured), like resolve_avatar.
    """
    if not sample_id:
        return None
    name = Path(sample_id).name
    candidate = settings.voice_samples_dir / name
    if candidate.exists() and candidate.suffix.lower() in VOICE_SAMPLE_EXTS:
        return candidate
    raise CatalogError(f"unknown voice_sample '{sample_id}'")


def list_builtin_avatars() -> list[str]:
    d = settings.avatars_dir
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if p.suffix.lower() in _MEDIA_EXTS)


def resolve_avatar(avatar_id: Optional[str]) -> Path:
    """Map an avatar_id to a file on disk. Uploaded ids win over built-ins."""
    if avatar_id is None:
        path = settings.avatars_dir / settings.default_avatar
        if not path.exists():
            raise CatalogError(f"default avatar missing at {path}")
        return path

    # Guard against path traversal in user-supplied ids.
    name = Path(avatar_id).name
    for base in (settings.upload_dir, settings.avatars_dir):
        candidate = base / name
        if candidate.exists() and candidate.suffix.lower() in _MEDIA_EXTS:
            return candidate
    raise CatalogError(f"unknown avatar_id '{avatar_id}'")


def is_allowed_upload(filename: str) -> bool:
    return Path(filename).suffix.lower() in _MEDIA_EXTS


# Subdirectory under upload_dir where soft-deleted uploads are quarantined.
# Kept under the upload root (same filesystem) so the move is atomic; the
# leading dot keeps `glob("*")` out of the trash automatically.
UPLOAD_TRASH_DIR = ".trash"


class BuiltinAvatarDeleteError(CatalogError):
    """Raised when a caller tries to delete a built-in (seeded) avatar."""


def delete_uploaded_avatar(avatar_id: str) -> Path:
    """Soft-delete an uploaded avatar by moving its file to upload_dir/.trash/.

    Only files that live under `settings.upload_dir` are eligible. Built-ins
    (under `settings.avatars_dir`) raise `BuiltinAvatarDeleteError`; unknown
    ids raise `CatalogError`. Path-traversal-safe (basename only).

    The move is to a sibling directory on the same filesystem (atomic rename)
    so the API contract holds even on a crash mid-call. Returns the new path
    in trash for logging / future restore. Per [[feedback_reversible_writes]]:
    the operator can `mv .trash/<file> .` to restore.
    """
    import os
    import time

    if not avatar_id:
        raise CatalogError("avatar_id required")
    name = Path(avatar_id).name
    if not name or name.startswith("."):
        raise CatalogError(f"unknown avatar_id '{avatar_id}'")

    # Refuse to delete built-ins even if a same-named file ALSO exists under
    # uploads (resolve_avatar prefers uploads, but the contract here is "never
    # touch seeded assets" — the seeded copy stays the source of truth).
    if (settings.avatars_dir / name).exists():
        raise BuiltinAvatarDeleteError(
            f"avatar '{name}' is built-in and cannot be deleted"
        )

    src = settings.upload_dir / name
    if not src.exists() or not src.is_file():
        raise CatalogError(f"unknown avatar_id '{avatar_id}'")
    if src.suffix.lower() not in _MEDIA_EXTS:
        raise CatalogError(f"unknown avatar_id '{avatar_id}'")

    trash = settings.upload_dir / UPLOAD_TRASH_DIR
    trash.mkdir(parents=True, exist_ok=True)
    # Unix epoch + original name → human-debuggable + collision-free under churn.
    stamp = int(time.time() * 1000)
    dest = trash / f"{stamp}_{name}"
    # If by extreme luck two delete calls land in the same millisecond, append
    # a counter so we never silently overwrite a prior trashed file.
    counter = 0
    while dest.exists():
        counter += 1
        dest = trash / f"{stamp}_{counter}_{name}"
    os.replace(src, dest)
    return dest


# ---- F1a: avatar display metadata (for the demo UI) ------------------------

def display_name_for(avatar_id: str) -> str:
    """Human-readable name derived from the avatar id.

    Built-in avatars are typically slug-cased (`business_man.png`); upload ids
    are uuid hexes (`<32 hex>.jpg`). For the former we title-case the stem; for
    the latter we surface a friendly fallback that hints at upload origin so the
    UI doesn't show a 32-char hex string.
    """
    stem = Path(avatar_id).stem
    # Uuid hex (32 lower-hex chars) → friendly fallback.
    if len(stem) == 32 and all(c in "0123456789abcdef" for c in stem):
        return f"Uploaded {stem[:8]}"
    cleaned = stem.replace("-", " ").replace("_", " ").strip()
    if not cleaned:
        return avatar_id
    return " ".join(part.capitalize() for part in cleaned.split())


_ASPECT_PORTRAIT = "portrait"
_ASPECT_LANDSCAPE = "landscape"
_ASPECT_SQUARE = "square"
_ASPECT_UNKNOWN = "unknown"


@lru_cache(maxsize=64)
def aspect_ratio_for(path_str: str) -> str:
    """Read media dimensions via ffprobe and bucket to portrait/landscape/square.

    Returns "unknown" if ffprobe isn't available or can't read the file. Bounded
    by `-probesize` / `-analyzeduration` so a malicious upload can't make
    ffprobe consume CPU/RAM (F1 LLM-Arena S4 — mirrors `_probe_audio_seconds`
    in main.py whose docstring spells out the unauth attack surface). Cache
    size is small (F1 LLM-Arena C8): the call is per-avatar, ~50 ms cold, so
    we trade a hotter recompute path for a tighter memory bound under
    upload churn.
    """
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                # S4: cap how much ffprobe reads on the unauth /avatars surface.
                "-probesize", "5M", "-analyzeduration", "5M",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=p=0", path_str,
            ],
            capture_output=True, text=True, timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return _ASPECT_UNKNOWN
    raw = out.stdout.strip().splitlines()
    if out.returncode != 0 or not raw:
        return _ASPECT_UNKNOWN
    try:
        w_s, h_s = raw[0].split(",")
        w, h = int(w_s), int(h_s)
    except (ValueError, IndexError):
        return _ASPECT_UNKNOWN
    if w <= 0 or h <= 0:
        return _ASPECT_UNKNOWN
    # 10% tolerance band keeps a 1024x1080 portrait from reading "square".
    if h > w * 1.1:
        return _ASPECT_PORTRAIT
    if w > h * 1.1:
        return _ASPECT_LANDSCAPE
    return _ASPECT_SQUARE


# Media types for the preview endpoint — narrow allowlist matches the upload gate.
PREVIEW_IMAGE_MEDIA = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


# ---- F1b: voice display metadata --------------------------------------------
# Static mapping from voice_id -> (human label, gender). Silero genders are
# documented in the upstream README; the XTTS speaker names are descriptive so
# we just title-case the leading name and pick a sensible gender. "unknown"
# is the graceful default for any voice not enumerated here.

_VOICE_METADATA: dict[str, tuple[str, str]] = {
    # --- Silero ru speakers (from snakers4/silero-models docs)
    "aidar":   ("Aidar",   "male"),
    "baya":    ("Baya",    "female"),
    "kseniya": ("Kseniya", "female"),
    "xenia":   ("Xenia",   "female"),
    "eugene":  ("Eugene",  "male"),
    # --- Silero en placeholder voices — gender is mixed across en_0..en_117
    # upstream; without an authoritative mapping we surface a friendly index
    # label and leave gender unknown so the demo doesn't lie.
    "en_0":  ("English Voice 0",  "unknown"),
    "en_1":  ("English Voice 1",  "unknown"),
    "en_2":  ("English Voice 2",  "unknown"),
    "en_10": ("English Voice 10", "unknown"),
    "en_50": ("English Voice 50", "unknown"),
    # --- XTTS v2 built-in studio speakers (names hint at gender)
    "Claribel Dervla":  ("Claribel Dervla",  "female"),
    "Daisy Studious":   ("Daisy Studious",   "female"),
    "Gracie Wise":      ("Gracie Wise",      "female"),
    "Alison Dietlinde": ("Alison Dietlinde", "female"),
    "Ana Florence":     ("Ana Florence",     "female"),
    "Andrew Chipper":   ("Andrew Chipper",   "male"),
    "Damien Black":     ("Damien Black",     "male"),
    "Viktor Eka":       ("Viktor Eka",       "male"),
    "Tammie Ema":       ("Tammie Ema",       "female"),
    "Sofia Hellen":     ("Sofia Hellen",     "female"),
}


def voice_display(voice_id: str) -> tuple[str, str]:
    """Return (name, gender) for a voice; falls back to id + 'unknown'."""
    return _VOICE_METADATA.get(voice_id, (voice_id, "unknown"))
