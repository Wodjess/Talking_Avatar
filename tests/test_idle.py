"""R1 idle-loop resolution tests (no GPU / no LivePortrait needed).

These exercise the AVATAR_MODE plumbing and the graceful-fallback contract:
the pipeline must never break the baseline when LivePortrait is absent.
"""
import pytest

from app.config import settings
from app.pipeline.idle import resolve_driving_avatar


@pytest.fixture()
def still(tmp_path):
    p = tmp_path / "portrait.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"fake-image-bytes")
    return p


@pytest.fixture()
def clip(tmp_path):
    p = tmp_path / "avatar.mp4"
    p.write_bytes(b"fake-video-bytes")
    return p


def test_image_mode_is_noop(monkeypatch, still):
    monkeypatch.setattr(settings, "avatar_mode", "image")
    assert resolve_driving_avatar(still) == still


def test_video_avatar_passthrough(monkeypatch, clip):
    # Even in video mode an avatar that is already a video needs no animation.
    monkeypatch.setattr(settings, "avatar_mode", "video")
    assert resolve_driving_avatar(clip) == clip


def test_video_mode_falls_back_when_liveportrait_absent(monkeypatch, tmp_path, still):
    # No /opt/LivePortrait on the test host -> driver.available() is False ->
    # we must degrade to the still image rather than raise.
    monkeypatch.setattr(settings, "avatar_mode", "video")
    monkeypatch.setattr(settings, "data_dir", tmp_path)  # idle_dir derives from this
    assert resolve_driving_avatar(still) == still


def test_explicit_mode_overrides_settings(monkeypatch, tmp_path, still):
    # The worker passes the mode persisted on the job; it must win over the
    # worker process's own settings.avatar_mode (cross-process desync guard).
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    # settings says image, but the job was created in video mode -> attempt idle
    # (LivePortrait absent here) -> graceful fallback to the still image.
    monkeypatch.setattr(settings, "avatar_mode", "image")
    assert resolve_driving_avatar(still, avatar_mode="video") == still

    # settings says video, but the job was created in image mode -> pure no-op.
    monkeypatch.setattr(settings, "avatar_mode", "video")
    assert resolve_driving_avatar(still, avatar_mode="image") == still
