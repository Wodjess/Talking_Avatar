"""R5: REALISM_PRESET resolution (Python side) + parity with worker-entrypoint.sh.

Two contracts the rest of R5 leans on:
1. `_apply_realism_preset()` fills in the four engine env vars from a preset name,
   without clobbering envs the deploy explicitly set, and rejects unknown presets.
2. The bash case-block in docker/worker-entrypoint.sh resolves the same mapping
   (so the weight-fetch gates see the same flags the API/worker process will).
   We parse it here so the two implementations cannot drift silently.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest


ENV_KEYS = ("AVATAR_MODE", "UPSCALE", "TTS_ENGINE", "LIPSYNC_ENGINE")
ENTRYPOINT = Path(__file__).resolve().parent.parent / "docker" / "worker-entrypoint.sh"


@pytest.fixture
def clean_env(monkeypatch):
    # Wipe the keys the preset touches so each test starts from a known empty state.
    for k in ("REALISM_PRESET", *ENV_KEYS):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _apply():
    # Import lazily so the monkeypatched env is observed.
    from app.config import _apply_realism_preset
    _apply_realism_preset()


def test_no_preset_is_noop(clean_env):
    _apply()
    for k in ENV_KEYS:
        assert k not in os.environ


def test_preset_max_fills_four_keys(clean_env):
    clean_env.setenv("REALISM_PRESET", "max")
    _apply()
    assert os.environ["AVATAR_MODE"] == "video"
    assert os.environ["UPSCALE"] == "gfpgan"
    assert os.environ["TTS_ENGINE"] == "xtts"
    assert os.environ["LIPSYNC_ENGINE"] == "sadtalker"


def test_preset_balanced_fills_four_keys(clean_env):
    clean_env.setenv("REALISM_PRESET", "balanced")
    _apply()
    assert os.environ["AVATAR_MODE"] == "video"
    assert os.environ["UPSCALE"] == "gfpgan"
    assert os.environ["TTS_ENGINE"] == "silero"
    assert os.environ["LIPSYNC_ENGINE"] == "musetalk"


def test_individual_env_wins_over_preset(clean_env):
    # The whole point of setdefault: a deploy can pick `max` and still override
    # ONE engine without restating the other three.
    clean_env.setenv("REALISM_PRESET", "max")
    clean_env.setenv("LIPSYNC_ENGINE", "dummy")  # override sadtalker -> dummy
    _apply()
    assert os.environ["LIPSYNC_ENGINE"] == "dummy"
    # The other three still come from `max`.
    assert os.environ["AVATAR_MODE"] == "video"
    assert os.environ["UPSCALE"] == "gfpgan"
    assert os.environ["TTS_ENGINE"] == "xtts"


@pytest.mark.parametrize("bad", ["MAX", "Max", "BALANCED", " max", "max ", "  balanced  "])
def test_preset_is_strict_lowercase_no_whitespace(clean_env, bad):
    """STRICT contract: Python rejects what bash would also reject — so a
    typo'd `REALISM_PRESET=Max` can't split-brain a deploy (API up, worker
    FATAL). See app/config.py:_apply_realism_preset docstring."""
    clean_env.setenv("REALISM_PRESET", bad)
    with pytest.raises(ValueError, match="REALISM_PRESET"):
        _apply()


@pytest.mark.parametrize("alias", ["", "none", "off"])
def test_empty_and_off_aliases_are_noop(clean_env, alias):
    clean_env.setenv("REALISM_PRESET", alias)
    _apply()
    for k in ENV_KEYS:
        assert k not in os.environ


def test_unknown_preset_raises(clean_env):
    clean_env.setenv("REALISM_PRESET", "ludicrous")
    with pytest.raises(ValueError, match="REALISM_PRESET"):
        _apply()


def test_settings_picks_up_preset_at_module_load(clean_env, monkeypatch):
    """End-to-end: REALISM_PRESET set BEFORE the Settings instance lands.

    Mirrors the deploy path (env set in compose -> uvicorn -> Settings()). We
    reimport the config module so its module-level `settings = get_settings()`
    re-runs against the patched env.
    """
    clean_env.setenv("REALISM_PRESET", "max")
    import importlib
    import app.config as cfg
    importlib.reload(cfg)
    try:
        assert cfg.settings.lipsync_engine == "sadtalker"
        assert cfg.settings.tts_engine == "xtts"
        assert cfg.settings.avatar_mode == "video"
        assert cfg.settings.upscale == "gfpgan"
    finally:
        # Restore the module to the test-suite's default state so other tests
        # aren't seeing leaked preset-resolved engines.
        for k in ENV_KEYS:
            monkeypatch.delenv(k, raising=False)
        monkeypatch.delenv("REALISM_PRESET", raising=False)
        importlib.reload(cfg)


# ---------------------------------------------------------------------------
# Parity: docker/worker-entrypoint.sh case-block MUST mirror _PRESETS exactly.
# ---------------------------------------------------------------------------
_CASE_RE = re.compile(
    r"case\s+\"\$\{REALISM_PRESET:-\}\"\s+in(?P<body>.*?)esac", re.DOTALL
)
_ARM_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z]+)\)(?P<body>.*?);;",
    re.DOTALL | re.MULTILINE,
)
_DEFAULT_RE = re.compile(r':\s+"\$\{(?P<key>[A-Z_]+):=(?P<val>[^}]+)\}"')


def _parse_entrypoint_presets() -> dict[str, dict[str, str]]:
    text = ENTRYPOINT.read_text()
    case_m = _CASE_RE.search(text)
    assert case_m, "worker-entrypoint.sh has no REALISM_PRESET case block"
    body = case_m.group("body")
    out: dict[str, dict[str, str]] = {}
    for arm in _ARM_RE.finditer(body):
        name = arm.group("name")
        # Collect every named arm (no whitelist) so a stray `extreme)` arm in
        # bash that drifted from Python is caught by the parity test instead
        # of being silently skipped.
        out[name] = dict(_DEFAULT_RE.findall(arm.group("body")))
    return out


def test_entrypoint_mirrors_python_presets():
    from app.config import _PRESETS

    parsed = _parse_entrypoint_presets()
    # Compare against _PRESETS keys (not a hard-coded literal) so a future R6
    # that adds e.g. "extreme" only edits config.py — no second-source bikeshed.
    assert set(parsed) == set(_PRESETS), (
        f"bash arms {sorted(parsed)} != python _PRESETS {sorted(_PRESETS)}"
    )
    for name, expected in _PRESETS.items():
        assert parsed[name] == expected, (
            f"docker/worker-entrypoint.sh preset '{name}' drifted from "
            f"app/config.py:_PRESETS: bash={parsed[name]} py={expected}"
        )


def _bash_resolve(env: dict[str, str]) -> dict[str, str]:
    """Source the entrypoint's preset block ONLY (skip downstream stages) and
    capture the resolved env. The block is delimited by an explicit comment
    sentinel (`# --- end R5 preset block ...`) so a future reformat of the
    debug echo line can't silently invalidate this parser."""
    text = ENTRYPOINT.read_text()
    end_marker = "# --- end R5 preset block"
    head, sep, _ = text.partition(end_marker)
    assert sep, "could not find end-of-block sentinel in worker-entrypoint.sh"
    snippet = head + "\n" + 'printf "%s\\n" "${AVATAR_MODE:-}|${UPSCALE:-}|${TTS_ENGINE:-}|${LIPSYNC_ENGINE:-}"\n'
    # Build a MINIMAL env — `os.environ` carries the conftest-injected
    # LIPSYNC_ENGINE=dummy etc., which would win over the preset via `:=`.
    proc = subprocess.run(
        ["bash", "-c", snippet],
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env},
        capture_output=True, text=True, check=True, timeout=10,
    )
    last = proc.stdout.strip().splitlines()[-1]
    a, u, t, l = last.split("|")
    return {"AVATAR_MODE": a, "UPSCALE": u, "TTS_ENGINE": t, "LIPSYNC_ENGINE": l}


def test_bash_preset_max_resolves_same_as_python():
    out = _bash_resolve({"REALISM_PRESET": "max"})
    assert out == {
        "AVATAR_MODE": "video", "UPSCALE": "gfpgan",
        "TTS_ENGINE": "xtts", "LIPSYNC_ENGINE": "sadtalker",
    }


def test_bash_preset_balanced_resolves_same_as_python():
    out = _bash_resolve({"REALISM_PRESET": "balanced"})
    assert out == {
        "AVATAR_MODE": "video", "UPSCALE": "gfpgan",
        "TTS_ENGINE": "silero", "LIPSYNC_ENGINE": "musetalk",
    }


def test_bash_individual_env_wins_over_preset():
    out = _bash_resolve({"REALISM_PRESET": "max", "LIPSYNC_ENGINE": "dummy"})
    assert out["LIPSYNC_ENGINE"] == "dummy"
    assert out["TTS_ENGINE"] == "xtts"


@pytest.mark.parametrize("bad", ["ludicrous", "MAX", "Max", " max", "max ", "  "])
def test_bash_rejects_strict_input(bad):
    """Bash mirrors Python's STRICT contract: only exact-case lowercase
    `balanced|max` and the empty/none/off aliases are accepted."""
    text = ENTRYPOINT.read_text()
    end_marker = "# --- end R5 preset block"
    head, _, _ = text.partition(end_marker)
    # Minimal env (no parent os.environ leak — defense in depth; also
    # prevents a conftest-injected LIPSYNC_ENGINE from confusing the result).
    proc = subprocess.run(
        ["bash", "-c", head],
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "REALISM_PRESET": bad},
        capture_output=True, text=True, timeout=10,
    )
    assert proc.returncode != 0, f"bash should reject REALISM_PRESET={bad!r}"
    assert "unknown" in proc.stderr.lower()


