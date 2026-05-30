"""R2 face-restoration tests (no GPU / no gfpgan install needed).

These exercise the UPSCALE plumbing and the graceful-fallback contract: a
finished, lip-synced video must survive every failure mode of the restorer
(disabled, missing weight, load error) untouched — a round never regresses the
baseline output.
"""
import pytest

from app.config import settings
from app.pipeline import upscale


@pytest.fixture()
def video(tmp_path):
    p = tmp_path / "job.mp4"
    p.write_bytes(b"original-lip-synced-bytes")
    return p


@pytest.fixture()
def audio(tmp_path):
    p = tmp_path / "job.wav"
    p.write_bytes(b"fake-wav")
    return p


@pytest.fixture(autouse=True)
def _reset_singleton():
    # The restorer is a process-wide singleton; clear it between tests so a
    # monkeypatched mode/setting can't leak across cases.
    upscale._restorer = None
    yield
    upscale._restorer = None


def test_off_is_noop(video, audio):
    before = video.read_bytes()
    assert upscale.maybe_restore(video=video, audio_path=audio, mode="off") is True
    assert video.read_bytes() == before


def test_off_via_settings(monkeypatch, video, audio):
    before = video.read_bytes()
    monkeypatch.setattr(settings, "upscale", "off")
    assert upscale.maybe_restore(video=video, audio_path=audio, mode=None) is True
    assert video.read_bytes() == before


def test_unknown_mode_keeps_original(video, audio):
    before = video.read_bytes()
    assert upscale.maybe_restore(video=video, audio_path=audio, mode="nope") is False
    assert video.read_bytes() == before


def test_gfpgan_unavailable_keeps_original(monkeypatch, video, audio):
    # No GFPGAN weight on the test host -> available() is False -> the original
    # lip-synced video must be left exactly as-is; maybe_restore returns False so
    # the caller can avoid caching this baseline clip as "restored".
    before = video.read_bytes()
    assert upscale.maybe_restore(video=video, audio_path=audio, mode="gfpgan") is False
    assert video.read_bytes() == before


def test_restore_failure_keeps_original(monkeypatch, video, audio):
    # If the restorer reports available but blows up mid-restore, the finished
    # job must still ship the original output (graceful-by-contract).
    class Boom(upscale.FaceRestorer):
        name = "gfpgan"

        def available(self):
            return True

        def restore_video(self, **kw):
            raise RuntimeError("simulated GPU OOM")

    monkeypatch.setattr(upscale, "_get_restorer", lambda mode: Boom())
    before = video.read_bytes()
    assert upscale.maybe_restore(video=video, audio_path=audio, mode="gfpgan") is False
    assert video.read_bytes() == before


def test_restore_frame_calls_enhance_not_restore(monkeypatch):
    # Guards the R2 blocker: GFPGANer's inference entrypoint is enhance(), there
    # is NO .restore(). A fake exposing ONLY enhance() must drive _restore_frame;
    # a future rename back to .restore() raises AttributeError here, loudly.
    np = pytest.importorskip("numpy")

    monkeypatch.setattr(settings, "gfpgan_model_path", "/nonexistent.pth")
    r = upscale.GFPGANRestorer()
    r.strength = 1.0  # full restoration -> returns the restored frame as-is (no cv2)

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    restored = np.full((4, 4, 3), 200, dtype=np.uint8)

    class FakeEnhancer:
        def __init__(self):
            self.called = 0

        def enhance(self, img, **kw):
            self.called += 1
            assert kw.get("only_center_face") is True and kw.get("paste_back") is True
            return None, None, restored

    fake = FakeEnhancer()
    out = r._restore_frame(frame, fake)
    assert fake.called == 1
    assert np.array_equal(out, restored)


def test_strength_clamped_and_nan_disables(monkeypatch):
    # NaN / <=0 / >1 strength must be normalized at load; <=0 disables restore.
    monkeypatch.setattr(settings, "gfpgan_model_path", "/nonexistent.pth")

    monkeypatch.setattr(settings, "upscale_strength", float("nan"))
    assert upscale.GFPGANRestorer().strength == 0.0
    monkeypatch.setattr(settings, "upscale_strength", -0.5)
    assert upscale.GFPGANRestorer().strength == 0.0
    monkeypatch.setattr(settings, "upscale_strength", 2.0)
    assert upscale.GFPGANRestorer().strength == 1.0
    monkeypatch.setattr(settings, "upscale_strength", 0.3)
    r = upscale.GFPGANRestorer()
    assert r.strength == pytest.approx(0.3)
    # strength<=0 -> available() False (no weight needed to decide), keeps baseline.
    monkeypatch.setattr(settings, "upscale_strength", 0.0)
    assert upscale.GFPGANRestorer().available() is False
