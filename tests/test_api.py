"""API-level tests: validation, job lifecycle and dedup.

These run without a GPU: Redis is faked and the Celery dispatch is stubbed, so
we exercise the API contract (not the ML pipeline). Run with: pytest -q
"""
import fakeredis
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(monkeypatch):
    from app import jobs, main

    fake = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(jobs, "_client", lambda: fake)

    dispatched = []
    monkeypatch.setattr(main.generate_video, "delay", lambda job_id: dispatched.append(job_id))

    c = TestClient(main.app)
    c.dispatched = dispatched
    return c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    # R5: /health surfaces the resolved engine fields so an operator can
    # self-verify a REALISM_PRESET=max deploy from Swagger.
    engines = body["engines"]
    assert engines["lipsync_engine"] == "dummy"  # set by conftest
    assert {"avatar_mode", "upscale", "tts_engine", "lipsync_engine",
            "realism_preset", "sadtalker_expression_scale"} <= set(engines)


def test_voices_and_avatars(client):
    voices = client.get("/voices").json()
    assert voices["default_ru"] == "aidar"
    assert any(v["id"] == "aidar" for v in voices["voices"])
    assert client.get("/avatars").status_code == 200


# ---- F1a: avatar metadata + preview endpoint -------------------------------

def test_avatars_response_carries_metadata(client):
    # F1a: /avatars now surfaces name + aspect_ratio + preview_url so the demo
    # UI can render an avatar grid without a second round-trip per item.
    body = client.get("/avatars").json()
    assert "default" in body and "avatars" in body
    assert body["avatars"], "expected at least one built-in avatar"
    for av in body["avatars"]:
        assert {"id", "builtin", "name", "aspect_ratio", "preview_url"} <= set(av)
        assert isinstance(av["name"], str) and av["name"]
        # aspect_ratio buckets the demo grid into the right slot; "unknown" is
        # the graceful-degradation value when ffprobe can't read the file.
        assert av["aspect_ratio"] in {"portrait", "landscape", "square", "unknown"}
        # preview_url is absolute (TestClient hits http://testserver/...).
        assert av["preview_url"].endswith(f"/avatars/{av['id']}/preview")


def test_avatar_preview_returns_image_for_builtin(client):
    # /avatars/{id}/preview for the default built-in PNG must return an image
    # body inline (no Content-Disposition: attachment), so the demo modal can
    # use the URL directly in an <img src="..."> tag.
    r = client.get("/avatars/default.png/preview")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/")
    assert "attachment" not in r.headers.get("content-disposition", "")
    assert len(r.content) > 0


def test_avatar_preview_unknown_404(client):
    assert client.get("/avatars/nope.png/preview").status_code == 404


def test_avatar_preview_path_traversal_blocked(client):
    # catalog.resolve_avatar takes only the basename, so a traversal probe is
    # 404, not 200-with-arbitrary-file-bytes.
    r = client.get("/avatars/..%2Fapp%2Fconfig.py/preview")
    assert r.status_code in (400, 404)


def test_display_name_for_friendly_uploads():
    from app.catalog import display_name_for

    # Built-in slug-cased -> Title Case
    assert display_name_for("business_man.png") == "Business Man"
    assert display_name_for("default.png") == "Default"
    # 32-char uuid hex upload -> a friendlier short label
    assert display_name_for("a" * 32 + ".jpg") == "Uploaded aaaaaaaa"


def test_aspect_ratio_for_unknown_when_path_missing():
    # F1a's aspect helper must degrade gracefully — a missing/unreadable file
    # must not 500 the /avatars enrichment loop.
    from app.catalog import aspect_ratio_for
    assert aspect_ratio_for("/no/such/path/at/all.png") == "unknown"


def test_empty_text_rejected(client):
    assert client.post("/jobs", json={"text": "   "}).status_code == 422


def test_too_long_text_rejected(client):
    assert client.post("/jobs", json={"text": "a" * 5000}).status_code == 422


def test_unknown_voice_rejected(client):
    r = client.post("/jobs", json={"text": "привет", "voice": "nope"})
    assert r.status_code == 422


def test_job_lifecycle_and_dedup(client):
    body = {"text": "Привет, это тест", "language": "ru", "voice": "aidar"}

    r1 = client.post("/jobs", json=body).json()
    assert r1["status"] == "queued" and r1["cached"] is False
    assert client.dispatched == [r1["job_id"]]

    # Identical request -> dedup hit, same job_id, no second dispatch.
    r2 = client.post("/jobs", json=body).json()
    assert r2["job_id"] == r1["job_id"] and r2["cached"] is True
    assert client.dispatched == [r1["job_id"]]

    status = client.get(f"/jobs/{r1['job_id']}").json()
    assert status["status"] == "queued"
    assert status["text"] == body["text"]

    # Video not ready yet -> 409.
    assert client.get(f"/jobs/{r1['job_id']}/video").status_code == 409


def test_dedup_is_mode_isolated(client, monkeypatch):
    # The SAME request under image vs video (idle-loop) mode produces a
    # different video, so it must NOT share a dedup/cache entry (R1).
    from app.config import settings

    body = {"text": "режим", "language": "ru", "voice": "aidar"}

    monkeypatch.setattr(settings, "avatar_mode", "image")
    r_img = client.post("/jobs", json=body).json()

    monkeypatch.setattr(settings, "avatar_mode", "video")
    r_vid = client.post("/jobs", json=body).json()

    assert r_vid["job_id"] != r_img["job_id"]
    assert r_vid["cached"] is False


def test_dedup_is_upscale_isolated(client, monkeypatch):
    # The SAME request with vs without face restoration produces a different
    # video, so flipping UPSCALE must NOT serve the stale non-restored clip (R2).
    from app.config import settings

    body = {"text": "апскейл", "language": "ru", "voice": "aidar"}

    monkeypatch.setattr(settings, "upscale", "off")
    r_off = client.post("/jobs", json=body).json()

    monkeypatch.setattr(settings, "upscale", "gfpgan")
    r_on = client.post("/jobs", json=body).json()

    assert r_on["job_id"] != r_off["job_id"]
    assert r_on["cached"] is False


def test_dedup_is_tts_engine_isolated(client, monkeypatch):
    # The SAME text under Silero vs XTTS yields a different voice, so the engine
    # is part of the dedup key — flipping TTS_ENGINE must not serve a stale clip
    # (R3). No explicit voice -> each engine resolves to its own default.
    from app.config import settings

    body = {"text": "движок", "language": "ru"}

    monkeypatch.setattr(settings, "tts_engine", "silero")
    r_sil = client.post("/jobs", json=body).json()

    monkeypatch.setattr(settings, "tts_engine", "xtts")
    r_xtts = client.post("/jobs", json=body).json()

    assert r_xtts["job_id"] != r_sil["job_id"]
    assert r_xtts["cached"] is False


def test_dedup_is_lipsync_engine_isolated(client, monkeypatch):
    # The SAME request under MuseTalk vs SadTalker yields a different video (R4
    # re-animates the whole head), so the lip-sync engine is part of the dedup
    # key — flipping LIPSYNC_ENGINE must not serve a stale clip.
    from app.config import settings

    body = {"text": "голова", "language": "ru", "voice": "aidar"}

    monkeypatch.setattr(settings, "lipsync_engine", "musetalk")
    r_mt = client.post("/jobs", json=body).json()

    monkeypatch.setattr(settings, "lipsync_engine", "sadtalker")
    r_st = client.post("/jobs", json=body).json()

    assert r_st["job_id"] != r_mt["job_id"]
    assert r_st["cached"] is False


def test_dedup_is_ref_eyeblink_isolated(client, monkeypatch):
    # Flipping the SadTalker ref-eyeblink clip changes blink CADENCE for the
    # SAME input, so the path is part of the dedup key — flipping
    # SADTALKER_REF_EYEBLINK must not serve a stale clip (R6.a).
    # F6-COR-5: hash now gates SadTalker-only knobs on the active engine, so
    # pin the test to sadtalker (conftest defaults to dummy).
    from app.config import settings

    body = {"text": "моргание", "language": "ru", "voice": "aidar"}
    monkeypatch.setattr(settings, "lipsync_engine", "sadtalker")

    monkeypatch.setattr(settings, "sadtalker_ref_eyeblink", "")
    r_off = client.post("/jobs", json=body).json()

    monkeypatch.setattr(settings, "sadtalker_ref_eyeblink", "/app/assets/blink_ref.mp4")
    r_on = client.post("/jobs", json=body).json()

    assert r_on["job_id"] != r_off["job_id"]
    assert r_on["cached"] is False


def test_dedup_is_idle_padding_isolated(client, monkeypatch):
    # The SAME request with vs without idle silence padding produces a different
    # video (different start/end frames + different total length), so the padding
    # value is part of the dedup key — flipping IDLE_PADDING_SEC must not serve
    # a stale clip (R6.c+d).
    # F6-COR-5: as above, pin the engine to sadtalker so the hash gate fires.
    from app.config import settings

    body = {"text": "тишина", "language": "ru", "voice": "aidar"}
    monkeypatch.setattr(settings, "lipsync_engine", "sadtalker")

    monkeypatch.setattr(settings, "idle_padding_sec", 0.0)
    r_off = client.post("/jobs", json=body).json()

    monkeypatch.setattr(settings, "idle_padding_sec", 0.4)
    r_on = client.post("/jobs", json=body).json()

    assert r_on["job_id"] != r_off["job_id"]
    assert r_on["cached"] is False


def test_f6_overrides_collapse_under_non_sadtalker_engine(client, monkeypatch):
    """F6-COR-5: under MuseTalk/Dummy the SadTalker-only knobs are dead state.
    Two requests differing ONLY by expression_scale must dedup-hit, not
    fragment the cache for byte-identical output."""
    from app.config import settings

    monkeypatch.setattr(settings, "lipsync_engine", "musetalk")

    body = {"text": "musetalk dedup", "language": "ru", "voice": "aidar"}
    a = client.post("/jobs", json=body).json()
    b = client.post("/jobs", json={**body, "expression_scale": 2.0}).json()
    c = client.post(
        "/jobs", json={**body, "still_mode": True, "idle_padding_sec": 1.5},
    ).json()

    # All three round-trip to the same job (cache hits) — engine ignores
    # SadTalker-only knobs, hash collapses them.
    assert a["job_id"] == b["job_id"] == c["job_id"]
    assert b["cached"] is True
    assert c["cached"] is True


def test_voices_response_carries_metadata(client):
    # F1b: /voices now surfaces name + gender so the demo voice picker can
    # chip-filter by gender and label entries human-readably.
    body = client.get("/voices").json()
    assert body["voices"]
    for v in body["voices"]:
        assert {"id", "language", "name", "gender", "preview_audio_url"} <= set(v)
        assert v["gender"] in {"male", "female", "unknown"}
        assert v["name"]
    # Spot-check curated mappings — Silero aidar = male, Claribel = female.
    by_id = {v["id"]: v for v in body["voices"]}
    if "aidar" in by_id:
        assert by_id["aidar"]["gender"] == "male"
        assert by_id["aidar"]["name"] == "Aidar"


def test_voices_reports_active_engine(client, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "tts_engine", "silero")
    v = client.get("/voices").json()
    assert v["engine"] == "silero" and v["supports_cloning"] is False
    assert v["default_ru"] == "aidar"

    monkeypatch.setattr(settings, "tts_engine", "xtts")
    v = client.get("/voices").json()
    assert v["engine"] == "xtts" and v["supports_cloning"] is True
    assert any(item["id"] == "Claribel Dervla" for item in v["voices"])


def test_unknown_xtts_voice_rejected(client, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "tts_engine", "xtts")
    # 'aidar' is a Silero voice, invalid for XTTS.
    r = client.post("/jobs", json={"text": "x", "language": "ru", "voice": "aidar"})
    assert r.status_code == 422


def test_voice_sample_rejected_for_non_cloning_engine(client, monkeypatch):
    # voice_sample only makes sense for an engine that clones; under Silero it
    # must 422 (before any sample lookup).
    from app.config import settings

    monkeypatch.setattr(settings, "tts_engine", "silero")
    r = client.post(
        "/jobs", json={"text": "клон", "language": "ru", "voice_sample": "whatever.wav"}
    )
    assert r.status_code == 422


def test_drop_dedup_mapping_forces_rerun(client):
    # When a requested restoration didn't run, the pipeline drops the reqhash
    # pointer; the next identical request must then create a fresh job (R2).
    from app import jobs

    body = {"text": "повтор", "language": "ru", "voice": "aidar"}
    r1 = client.post("/jobs", json=body).json()
    assert r1["cached"] is False

    job = jobs.get_job(r1["job_id"])
    jobs.drop_dedup_mapping(job["req_hash"])

    r2 = client.post("/jobs", json=body).json()
    assert r2["job_id"] != r1["job_id"] and r2["cached"] is False


def test_unknown_job_404(client):
    assert client.get("/jobs/deadbeef").status_code == 404
    assert client.get("/jobs/deadbeef/video").status_code == 404


# ---- F1c: inline video headers + range support ----------------------------

def test_video_response_is_inline_not_attachment(client, monkeypatch, tmp_path):
    # The demo modal embeds the URL in a <video src="..."> tag; the browser
    # must play it, not download it. Pre-F1c the FileResponse used `filename=`
    # which silently set Content-Disposition: attachment.
    from app import jobs as job_module

    mp4 = tmp_path / "ok.mp4"
    mp4.write_bytes(b"\x00fakemp4")
    monkeypatch.setattr(
        job_module, "get_job",
        lambda jid: {
            "job_id": jid, "status": "done", "result_path": str(mp4),
        } if jid == "ok" else None,
    )

    r = client.get("/jobs/ok/video")
    assert r.status_code == 200
    cd = r.headers.get("content-disposition", "")
    assert cd.startswith("inline"), f"expected inline, got {cd!r}"
    assert r.headers.get("accept-ranges") == "bytes"


# ---- F1d: poster endpoint --------------------------------------------------

def test_status_response_poster_url_set_when_done(client, monkeypatch, tmp_path):
    # JobStatusResponse must expose poster_url alongside result_url so the
    # frontend can populate <video poster="..."> without a second round-trip.
    from app import jobs as job_module

    mp4 = tmp_path / "p.mp4"
    mp4.write_bytes(b"\x00fakemp4")
    monkeypatch.setattr(
        job_module, "get_job",
        lambda jid: {
            "job_id": jid, "status": "done", "result_path": str(mp4),
            "text": "hi", "language": "ru", "voice": "aidar",
        } if jid == "p" else None,
    )

    body = client.get("/jobs/p").json()
    assert body["result_url"].endswith("/jobs/p/video")
    assert body["poster_url"].endswith("/jobs/p/poster")


def test_poster_unavailable_when_job_not_done(client, monkeypatch):
    from app import jobs as job_module
    monkeypatch.setattr(
        job_module, "get_job",
        lambda jid: {"job_id": jid, "status": "processing"},
    )
    r = client.get("/jobs/x/poster")
    assert r.status_code == 409


def test_poster_404_for_unknown_job(client):
    assert client.get("/jobs/deadbeef/poster").status_code == 404


# ---- F1h: title field on POST/GET jobs -------------------------------------

def test_title_persisted_and_echoed(client):
    body = {"text": "тест", "language": "ru", "voice": "aidar", "title": "  Welcome  "}
    r1 = client.post("/jobs", json=body).json()
    status = client.get(f"/jobs/{r1['job_id']}").json()
    # Trimmed at the validator boundary; nulls/empties round-trip as None.
    assert status["title"] == "Welcome"


def test_title_optional_when_omitted(client):
    body = {"text": "без титла", "language": "ru", "voice": "aidar"}
    r1 = client.post("/jobs", json=body).json()
    status = client.get(f"/jobs/{r1['job_id']}").json()
    assert status.get("title") is None


def test_title_too_long_rejected(client):
    body = {"text": "x", "language": "ru", "voice": "aidar", "title": "a" * 101}
    assert client.post("/jobs", json=body).status_code == 422


def test_title_not_part_of_dedup_key(client):
    # Two requests with the same TEXT but different titles must dedup to the
    # same job_id — title is a UI label, not a render input (F1h).
    body_a = {"text": "одинаково", "language": "ru", "voice": "aidar", "title": "Alpha"}
    body_b = {"text": "одинаково", "language": "ru", "voice": "aidar", "title": "Beta"}
    j1 = client.post("/jobs", json=body_a).json()
    j2 = client.post("/jobs", json=body_b).json()
    assert j1["job_id"] == j2["job_id"]
    assert j2["cached"] is True


# ---- F1g: DELETE /jobs/{id} ------------------------------------------------

def test_delete_job_removes_state_and_dedup(client):
    body = {"text": "удалить", "language": "ru", "voice": "aidar"}
    r1 = client.post("/jobs", json=body).json()
    job_id = r1["job_id"]

    assert client.delete(f"/jobs/{job_id}").status_code == 204
    # Subsequent GET 404s — Redis state gone.
    assert client.get(f"/jobs/{job_id}").status_code == 404
    # Subsequent identical POST creates a fresh job (dedup pointer dropped too).
    r2 = client.post("/jobs", json=body).json()
    assert r2["job_id"] != job_id and r2["cached"] is False


def test_delete_unknown_job_404(client):
    assert client.delete("/jobs/deadbeef").status_code == 404


# ---- F1f: GET /jobs list ---------------------------------------------------

def test_jobs_list_newest_first(client):
    # Three jobs created back-to-back; index returns newest first.
    j1 = client.post("/jobs", json={"text": "first", "language": "ru", "voice": "aidar"}).json()
    j2 = client.post("/jobs", json={"text": "second", "language": "ru", "voice": "aidar"}).json()
    j3 = client.post("/jobs", json={"text": "third", "language": "ru", "voice": "aidar"}).json()

    body = client.get("/jobs").json()
    ids = [j["job_id"] for j in body["jobs"]]
    # All three present, newest first.
    assert ids[:3] == [j3["job_id"], j2["job_id"], j1["job_id"]]


def test_jobs_list_status_filter(client):
    j1 = client.post("/jobs", json={"text": "queued", "language": "ru", "voice": "aidar"}).json()

    # No queued jobs visible when we ask for status=done.
    body = client.get("/jobs?status=done").json()
    assert all(j["status"] == "done" for j in body["jobs"])
    assert j1["job_id"] not in [j["job_id"] for j in body["jobs"]]

    # The queued job IS visible under status=queued.
    body = client.get("/jobs?status=queued").json()
    assert any(j["job_id"] == j1["job_id"] for j in body["jobs"])


def test_jobs_list_cursor_pagination(client):
    # Five jobs; ask for limit=2, expect a cursor on the first page and the
    # next page picks up where it left off.
    ids = []
    for i in range(5):
        r = client.post("/jobs", json={"text": f"page-{i}", "language": "ru", "voice": "aidar"}).json()
        ids.append(r["job_id"])

    page1 = client.get("/jobs?limit=2").json()
    assert len(page1["jobs"]) == 2
    assert page1["next_cursor"] is not None

    page2 = client.get(f"/jobs?limit=2&cursor={page1['next_cursor']}").json()
    assert len(page2["jobs"]) == 2
    # No overlap between pages.
    page1_ids = {j["job_id"] for j in page1["jobs"]}
    page2_ids = {j["job_id"] for j in page2["jobs"]}
    assert page1_ids.isdisjoint(page2_ids)


def test_jobs_list_invalid_cursor_rejected(client):
    assert client.get("/jobs?cursor=not-a-float").status_code == 422
    assert client.get("/jobs?limit=0").status_code == 422
    assert client.get("/jobs?limit=999").status_code == 422


def test_jobs_list_removes_deleted_job(client):
    j = client.post("/jobs", json={"text": "vanish", "language": "ru", "voice": "aidar"}).json()
    assert j["job_id"] in {x["job_id"] for x in client.get("/jobs").json()["jobs"]}
    client.delete(f"/jobs/{j['job_id']}")
    assert j["job_id"] not in {x["job_id"] for x in client.get("/jobs").json()["jobs"]}


# ---- F1e: progress + stage on JobStatusResponse ----------------------------

def test_status_response_carries_progress_and_stage_fields(client, monkeypatch):
    # F1e: GET /jobs/{id} surfaces progress + stage so the frontend can drive a
    # real progress bar / step indicator rather than an indeterminate spinner.
    # F1 LLM-Arena U1: stage values are TZ-aligned `lip_sync` (underscore), not
    # the round-1 `lipsync`.
    from app import jobs as job_module
    monkeypatch.setattr(
        job_module, "get_job",
        lambda jid: {
            "job_id": jid, "status": "processing",
            "stage": "lip_sync", "progress": "50",
            "text": "hi", "language": "ru",
        } if jid == "p1" else None,
    )
    body = client.get("/jobs/p1").json()
    assert body["stage"] == "lip_sync"
    assert body["progress"] == 50


def test_status_response_progress_optional_when_missing(client, monkeypatch):
    # A pre-F1e job hash has no progress/stage; surface as null without 500.
    from app import jobs as job_module
    monkeypatch.setattr(
        job_module, "get_job",
        lambda jid: {
            "job_id": jid, "status": "queued",
            "text": "hi", "language": "ru",
        },
    )
    body = client.get("/jobs/anyid").json()
    assert body.get("progress") is None
    assert body.get("stage") is None


def test_pipeline_emits_stage_transitions(monkeypatch, tmp_path):
    # The worker must call jobs.update_job with stage + progress at each
    # transition so polling sees real signal, not just queued -> done.
    from app import jobs as job_module
    from app.config import settings
    from app.pipeline import pipeline as pl
    from app.pipeline import upscale as upscale_module

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    job = {
        "job_id": "jp", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "image",
        "upscale": "gfpgan", "tts_engine": "silero", "voice_sample": "",
        "lipsync_engine": "musetalk", "req_hash": "h",
    }
    monkeypatch.setattr(job_module, "get_job", lambda jid: job)
    seen_updates: list[dict] = []
    monkeypatch.setattr(job_module, "update_job",
                        lambda jid, **kw: seen_updates.append(kw))
    monkeypatch.setattr(pl, "resolve_avatar", lambda aid: tmp_path / "av.png")
    monkeypatch.setattr(pl, "resolve_voice_sample", lambda sid: None)
    monkeypatch.setattr(pl, "resolve_driving_avatar", lambda p, **kw: p)

    class FakeTTS:
        def synthesize(self, **kw):
            kw["out_path"].parent.mkdir(parents=True, exist_ok=True)
            kw["out_path"].write_bytes(b"wav")
            return 1.0

    class FakeLip:
        def generate(self, **kw):
            kw["out_path"].parent.mkdir(parents=True, exist_ok=True)
            kw["out_path"].write_bytes(b"mp4")

    monkeypatch.setattr(pl.tts, "get_engine", lambda kind=None: FakeTTS())
    monkeypatch.setattr(pl, "get_engine", lambda kind=None: FakeLip())
    monkeypatch.setattr(upscale_module, "maybe_restore", lambda **kw: True)

    pl.run_pipeline("jp")

    # Collect stage transitions in order.
    stages = [u.get("stage") for u in seen_updates if "stage" in u]
    assert "queued" in stages
    assert "tts" in stages
    assert "lip_sync" in stages
    assert "upscale" in stages
    assert "done" in stages
    # Final update marks done + progress 100.
    final = next(u for u in reversed(seen_updates) if u.get("stage") == "done")
    assert final.get("progress") == 100
    assert final.get("status") == "done"


# ---- F1 LLM-Arena fixes ----------------------------------------------------

def test_jobs_list_status_done_filter_is_concrete(client):
    # F1 LLM-Arena C6: the original test asserted `all(... == 'done' for ...)`
    # on an empty list (the dummy engine never reaches done), so the filter
    # behaviour was vacuously true. Write a done job DIRECTLY into the fake
    # Redis hash + index zset so the filter has something to compare against.
    from app import jobs as job_module
    import datetime as _dt
    r = job_module._client()
    job_id = "done_concrete"
    r.hset(f"job:{job_id}", mapping={
        "job_id": job_id, "status": "done", "text": "hi", "language": "ru",
        "voice": "aidar", "created_at": _dt.datetime.now().isoformat(),
        "result_path": "/tmp/nope.mp4",
    })
    r.zadd("jobs:index", {job_id: 10**12})

    body = client.get("/jobs?status=done").json()
    assert any(j["job_id"] == job_id for j in body["jobs"])
    assert all(j["status"] == "done" for j in body["jobs"])


def test_jobs_list_scrubs_text_and_title(client):
    # F1 LLM-Arena S1 minimum: list rows must NOT echo `text` or `title` so an
    # unauth caller can't enumerate other tenants' prompts on /testtask.
    j = client.post(
        "/jobs",
        json={"text": "не показывайте", "language": "ru", "voice": "aidar",
              "title": "Sekret"},
    ).json()
    page = client.get("/jobs").json()
    row = next(x for x in page["jobs"] if x["job_id"] == j["job_id"])
    assert row["text"] is None
    assert row["title"] is None
    # The full record IS available via GET /jobs/{id} (uuid-guarded).
    full = client.get(f"/jobs/{j['job_id']}").json()
    assert full["text"] == "не показывайте"
    assert full["title"] == "Sekret"


def test_title_rejects_control_characters(client):
    # F1 LLM-Arena S2: control bytes in titles can split log records / inject
    # terminal escapes / become an XSS vector when reflected to the FE.
    body = {"text": "a", "language": "ru", "voice": "aidar",
            "title": "before\x00after"}
    assert client.post("/jobs", json=body).status_code == 422

    body["title"] = "newline\nrow"
    assert client.post("/jobs", json=body).status_code == 422


def test_cursor_empty_string_rejected_not_silently_paged(client):
    # F1 LLM-Arena CR-X1: `if cursor:` swallowed cursor='' / cursor='0' and
    # treated them as "no cursor". With `is not None`, the empty string flows
    # through the validator and 422s (it's not a valid float).
    assert client.get("/jobs?cursor=").status_code == 422


def test_cursor_nan_or_inf_returns_422_not_500(client):
    # F1 LLM-Arena C5+S8: float('nan') / float('inf') parse fine but break
    # Redis ZREVRANGEBYSCORE with `(nan`. Reject loudly at 422 rather than
    # crashing with a 500 traceback.
    for bad in ("nan", "inf", "-inf", "1e400"):
        r = client.get(f"/jobs?cursor={bad}")
        assert r.status_code == 422, f"cursor={bad!r} should 422; got {r.status_code}"


def test_progress_null_on_failed_status(client, monkeypatch):
    # F1 LLM-Arena U4: failed jobs must NOT report progress=100 — a FE that
    # gates on `progress === 100` would otherwise mistake them for done.
    from app import jobs as job_module
    monkeypatch.setattr(
        job_module, "get_job",
        lambda jid: {
            "job_id": jid, "status": "failed", "stage": "failed",
            "progress": "",
            "text": "hi", "language": "ru", "error": "boom",
        } if jid == "f1" else None,
    )
    body = client.get("/jobs/f1").json()
    assert body["status"] == "failed"
    assert body["stage"] == "failed"
    assert body.get("progress") is None


def test_progress_malformed_logged_and_null(client, monkeypatch, caplog):
    # F1 LLM-Arena C7+D13: a corrupted Redis 'progress' value must drop to
    # null WITH a log warning so the corruption is observable.
    import logging
    from app import jobs as job_module
    monkeypatch.setattr(
        job_module, "get_job",
        lambda jid: {
            "job_id": jid, "status": "processing",
            "progress": "not-a-number", "stage": "tts",
            "text": "x", "language": "ru",
        } if jid == "m1" else None,
    )
    with caplog.at_level(logging.WARNING):
        body = client.get("/jobs/m1").json()
    assert body.get("progress") is None
    assert any("malformed progress" in r.getMessage() for r in caplog.records)


def test_delete_job_in_flight_guards_against_zombie_hash(client, monkeypatch):
    # F1 LLM-Arena C3: a worker that calls update_job AFTER delete_job
    # must NOT recreate the hash with only partial fields. With the EXISTS
    # guard, the post-delete update silently no-ops.
    from app import jobs as job_module
    body = {"text": "guard", "language": "ru", "voice": "aidar"}
    j = client.post("/jobs", json=body).json()
    job_id = j["job_id"]

    assert client.delete(f"/jobs/{job_id}").status_code == 204
    # Simulate a worker that hadn't seen the delete: a deferred update_job.
    job_module.update_job(job_id, stage="lip_sync", progress=50)
    # The hash should still be absent — no zombie row.
    assert job_module.get_job(job_id) is None
    # GET /jobs/{id} still 404s after the would-be zombie write.
    assert client.get(f"/jobs/{job_id}").status_code == 404


def test_pipeline_emits_failed_stage_on_exception(monkeypatch, tmp_path):
    from app import jobs as job_module
    from app.config import settings
    from app.pipeline import pipeline as pl

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    job = {
        "job_id": "jf", "status": "queued", "text": "hi", "language": "en",
        "voice": "en_0", "avatar_id": "", "avatar_mode": "image",
        "upscale": "off", "tts_engine": "silero", "voice_sample": "",
        "lipsync_engine": "musetalk", "req_hash": "h",
    }
    monkeypatch.setattr(job_module, "get_job", lambda jid: job)
    seen: list[dict] = []
    monkeypatch.setattr(job_module, "update_job",
                        lambda jid, **kw: seen.append(kw))
    monkeypatch.setattr(pl, "resolve_avatar", lambda aid: tmp_path / "av.png")
    monkeypatch.setattr(pl, "resolve_voice_sample", lambda sid: None)
    monkeypatch.setattr(pl, "resolve_driving_avatar", lambda p, **kw: p)

    class BoomTTS:
        def synthesize(self, **kw):
            raise RuntimeError("kaboom")

    monkeypatch.setattr(pl.tts, "get_engine", lambda kind=None: BoomTTS())

    pl.run_pipeline("jf")

    final = next(u for u in reversed(seen) if u.get("status") == "failed")
    assert final.get("stage") == "failed"
    assert "kaboom" in (final.get("error") or "")


def test_f6_overrides_enter_dedup_hash_and_persist(client, monkeypatch):
    """F6: per-job expression_scale / idle_padding_sec / still_mode each split
    the cache key, and the resolved values land on the job hash so the worker
    reads exactly what the API priced into the dedup decision.
    F6-COR-5: SadTalker engine pinned so the hash-gate fires (conftest defaults
    to dummy, which collapses these knobs by design)."""
    from app import jobs as job_module
    from app.config import settings

    monkeypatch.setattr(settings, "lipsync_engine", "sadtalker")
    base = {"text": "f6 dedup", "language": "ru", "voice": "aidar"}

    a = client.post("/jobs", json=base).json()
    b = client.post("/jobs", json={**base, "expression_scale": 0.8}).json()
    c = client.post("/jobs", json={**base, "expression_scale": 0.8, "still_mode": True}).json()
    d = client.post("/jobs", json={**base, "idle_padding_sec": 1.0}).json()

    # All distinct job_ids (no cache collisions).
    ids = {a["job_id"], b["job_id"], c["job_id"], d["job_id"]}
    assert len(ids) == 4

    # F6-COR-6: persisted values pin to a single canonical serialisation —
    # HSET serialises `int(bool)` as "0"/"1" exactly. Loosening this masks
    # regressions where someone writes the literal string "False" instead.
    jb = job_module.get_job(b["job_id"])
    assert float(jb["sadtalker_expression_scale"]) == 0.8
    assert jb["sadtalker_still"] == "0"

    jc = job_module.get_job(c["job_id"])
    assert float(jc["sadtalker_expression_scale"]) == 0.8
    assert jc["sadtalker_still"] == "1"

    jd = job_module.get_job(d["job_id"])
    assert float(jd["idle_padding_sec"]) == 1.0


def test_f6_null_overrides_fall_through_to_defaults(client, monkeypatch):
    """A request that omits the F6 fields gets the deploy's settings defaults
    on the job hash — same as a pre-F6 caller. F6-COR-7: pin the still_mode
    fallback path explicitly; the None-vs-False-vs-bool(settings) branch is
    regression-prone. F6-COR-5: persistence happens regardless of engine —
    only the HASH gate cares — so we don't need to pin the engine here."""
    from app import jobs as job_module
    from app.config import settings

    monkeypatch.setattr(settings, "lipsync_engine", "sadtalker")
    r = client.post(
        "/jobs",
        json={"text": "fallback", "language": "ru", "voice": "aidar"},
    ).json()
    j = job_module.get_job(r["job_id"])
    assert float(j["sadtalker_expression_scale"]) == round(
        float(settings.sadtalker_expression_scale), 4
    )
    assert float(j["idle_padding_sec"]) == round(float(settings.idle_padding_sec), 3)
    assert j["sadtalker_still"] == str(int(bool(settings.sadtalker_still)))
    assert j["sadtalker_preprocess"] == (settings.sadtalker_preprocess or "").lower()


def test_f6_out_of_range_overrides_422(client):
    """Pydantic bounds reject values outside [0.5, 2.5] for expression_scale,
    [0, 3] for idle_padding_sec — no silent clamp at the API boundary."""
    bad = client.post(
        "/jobs",
        json={"text": "x", "language": "ru", "voice": "aidar", "expression_scale": 5.0},
    )
    assert bad.status_code == 422
    bad2 = client.post(
        "/jobs",
        json={"text": "x", "language": "ru", "voice": "aidar", "idle_padding_sec": 9.0},
    )
    assert bad2.status_code == 422


# ---- R7-gaze: dedup isolation + persistence --------------------------------

def test_r7gaze_override_splits_cache_and_persists(client, monkeypatch):
    """R7-gaze: `gaze_pass` enters the dedup hash so two identical requests
    differing only in gaze flag get distinct cache entries — flipping the
    polish stage post-hoc must not serve a stale un-gazed mp4 as if it had
    the pass applied. Also pins the persisted value on the job hash so the
    worker reads what the API priced."""
    from app import jobs as job_module
    from app.config import settings

    # The conftest engine is "dummy" — gaze hash inclusion is engine-agnostic
    # (it's orthogonal to SadTalker/MuseTalk, runs on the final mp4 only).
    base = {"text": "gaze dedup", "language": "ru", "voice": "aidar"}
    a = client.post("/jobs", json={**base, "gaze_pass": "off"}).json()
    b = client.post("/jobs", json={**base, "gaze_pass": "on"}).json()

    assert a["job_id"] != b["job_id"]
    # Persisted on the job hash so the worker reads what the API hashed.
    assert job_module.get_job(a["job_id"])["gaze_pass"] == "off"
    assert job_module.get_job(b["job_id"])["gaze_pass"] == "on"


def test_r7gaze_null_falls_through_to_settings_default(client, monkeypatch):
    """Omitting `gaze_pass` falls through to settings.gaze_pass (the deploy's
    GAZE_PASS env) — same pattern as F6 expression_scale's null fallback."""
    from app import jobs as job_module
    from app.config import settings

    monkeypatch.setattr(settings, "gaze_pass", "on")
    r = client.post("/jobs", json={"text": "fallback", "language": "ru", "voice": "aidar"}).json()
    assert job_module.get_job(r["job_id"])["gaze_pass"] == "on"


def test_r7gaze_invalid_literal_422(client):
    """Pydantic Literal["off","on"] rejects unrecognised values at the API
    boundary — no silent coerce."""
    bad = client.post(
        "/jobs",
        json={"text": "x", "language": "ru", "voice": "aidar", "gaze_pass": "maybe"},
    )
    assert bad.status_code == 422


# ---- F7: DELETE /avatars/{id} (soft-delete) --------------------------------

def _seed_uploaded_avatar(name: str = "u123.png") -> "tuple[object, object]":
    """Drop a fake uploaded avatar file under settings.upload_dir/. Returns
    (src_path, trash_dir) so the test can assert the move + restore semantics."""
    from app.config import settings

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    src = settings.upload_dir / name
    # 1-byte payload — DELETE only moves the file, contents don't matter.
    src.write_bytes(b"\x89")
    return src, settings.upload_dir / "_will_be_trash"


def test_delete_uploaded_avatar_soft_deletes_and_drops_from_listing(client):
    """F7: DELETE on an uploaded avatar moves the file to upload .trash and
    the next /avatars listing no longer surfaces it. Per [[feedback_reversible_writes]]
    the trash file is preserved so the operator can recover from a misclick."""
    from app.config import settings

    src, _ = _seed_uploaded_avatar("delme.png")
    listed_before = {av["id"] for av in client.get("/avatars").json()["avatars"]}
    assert "delme.png" in listed_before

    r = client.delete("/avatars/delme.png")
    assert r.status_code == 204
    assert not src.exists(), "source file should have been moved out of uploads"

    # Trash content survived (soft-delete contract).
    trash = settings.upload_dir / ".trash"
    trashed = [p for p in trash.iterdir() if p.name.endswith("_delme.png")]
    assert len(trashed) == 1
    assert trashed[0].read_bytes() == b"\x89"

    listed_after = {av["id"] for av in client.get("/avatars").json()["avatars"]}
    assert "delme.png" not in listed_after

    # Cleanup test artifact so a re-run starts clean.
    trashed[0].unlink()


def test_delete_unknown_avatar_404(client):
    """An id with no file under settings.upload_dir is a 404, not a silent OK."""
    r = client.delete("/avatars/nope_doesntexist.png")
    assert r.status_code == 404


def test_delete_builtin_avatar_rejected_422(client):
    """F7 must refuse to touch the seeded asset catalog — built-ins are
    immutable. 422 (semantic 'unprocessable') matches FastAPI's validation idiom."""
    body = client.get("/avatars").json()
    builtin = next(av["id"] for av in body["avatars"] if av["builtin"])

    r = client.delete(f"/avatars/{builtin}")
    assert r.status_code == 422

    # Sanity: built-in still listed after the rejected attempt.
    body2 = client.get("/avatars").json()
    assert any(av["id"] == builtin for av in body2["avatars"])


def test_delete_avatar_path_traversal_safe(client):
    """`..` / absolute paths must NOT escape the upload root. Mirrors the
    GET /avatars/{id}/preview traversal pin (test_avatar_preview_path_traversal_blocked)."""
    r = client.delete("/avatars/..%2Fapp%2Fconfig.py")
    # Either 404 (catalog rejects) or 400 (router rejects) — never 204
    # (no file should ever be moved out of /app/).
    assert r.status_code in (400, 404)


def test_delete_avatar_drops_preview_cache(client, tmp_path):
    """Video avatars have a cached first-frame poster at data_dir/previews/{id}.jpg.
    A delete must drop it so a future upload reusing the basename can't surface
    a stale poster (also: don't leak disk on heavy upload-delete-upload churn)."""
    from app.config import settings

    src, _ = _seed_uploaded_avatar("clip.mp4")
    cache_dir = settings.data_dir / "previews"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "clip.mp4.jpg"
    cache.write_bytes(b"\xff\xd8\xff")  # tiny JPEG SOI

    r = client.delete("/avatars/clip.mp4")
    assert r.status_code == 204
    assert not cache.exists()

    # Cleanup trash entry.
    for p in (settings.upload_dir / ".trash").iterdir():
        if p.name.endswith("_clip.mp4"):
            p.unlink()
