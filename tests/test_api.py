"""Quick checks of the web API.

The analysis pipeline is swapped for a stand-in, so no model is loaded and this
file runs in seconds. What is checked is the app around the models: routes,
input checks, upload handling and error messages.
"""

import io
import os

import pytest


@pytest.fixture()
def fake_pipeline(app_module, monkeypatch):
    """Replace analyze_post with a stand-in that records what it was given."""
    calls = []

    def fake(text=None, image_path=None, audio_path=None, use_llm=True):
        calls.append({
            "text": text, "image_path": image_path, "audio_path": audio_path, "use_llm": use_llm,
            "image_existed": bool(image_path) and os.path.isfile(image_path),
            "audio_existed": bool(audio_path) and os.path.isfile(audio_path),
        })
        return {"label": "NEUTRAL", "confidence": 0.5}

    monkeypatch.setattr(app_module, "analyze_post", fake)
    return calls


def post(client, **fields):
    return client.post("/api/analyze", data=fields, content_type="multipart/form-data")


# ---- pages and read-only endpoints -------------------------------------------

def test_health_reports_status(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert set(r.get_json()) == {"ready", "error"}


@pytest.mark.parametrize("path", ["/", "/classic"])
def test_pages_are_served(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert b"<html" in r.data.lower()


def test_metrics_endpoint_answers(client):
    r = client.get("/api/metrics")
    assert r.status_code == 200
    assert "available" in r.get_json()


def test_stream_endpoint_answers_even_without_data(client):
    r = client.get("/api/stream")
    assert r.status_code == 200
    assert isinstance(r.get_json(), dict)


@pytest.mark.parametrize("name", ["happy.png", "speech_positive.wav"])
def test_sample_media_is_served(client, name):
    assert client.get(f"/samples/{name}").status_code == 200


@pytest.mark.parametrize("name", ["posts.jsonl", "missing.png", "..%2Fapp.py"])
def test_other_sample_paths_are_refused(client, name):
    assert client.get(f"/samples/{name}").status_code == 404


# ---- input checks ---------------------------------------------------------------

def test_analyze_needs_some_input(client, fake_pipeline):
    r = post(client)
    assert r.status_code == 400
    assert "at least one" in r.get_json()["error"]
    assert fake_pipeline == []


def test_blank_caption_counts_as_no_input(client, fake_pipeline):
    r = post(client, text="   \n  ")
    assert r.status_code == 400
    assert fake_pipeline == []


def test_caption_is_trimmed_and_passed_on(client, fake_pipeline):
    r = post(client, text="  hello world  ")
    assert r.status_code == 200
    assert r.get_json()["label"] == "NEUTRAL"
    call = fake_pipeline[0]
    assert call["text"] == "hello world"
    assert call["image_path"] is None and call["audio_path"] is None
    assert call["use_llm"] is False


def test_explain_box_turns_on_the_language_model(client, fake_pipeline):
    post(client, text="hi", explain="llm")
    assert fake_pipeline[0]["use_llm"] is True


# ---- uploads ----------------------------------------------------------------------

def test_uploads_reach_the_pipeline_and_are_deleted_after(client, fake_pipeline):
    r = post(client,
             image=(io.BytesIO(b"image bytes"), "Photo.JPG"),
             audio=(io.BytesIO(b"audio bytes"), "clip.mp3"))
    assert r.status_code == 200
    call = fake_pipeline[0]
    assert call["image_existed"] and call["audio_existed"]
    assert call["image_path"].endswith(".jpg") and call["audio_path"].endswith(".mp3")
    assert not os.path.exists(call["image_path"])
    assert not os.path.exists(call["audio_path"])


def test_upload_name_cannot_choose_where_the_file_goes(client, fake_pipeline):
    post(client, image=(io.BytesIO(b"x"), "../../evil name.p;n g"))
    saved = fake_pipeline[0]["image_path"]
    name = os.path.basename(saved)
    assert name.startswith("image-") and name.endswith(".png")
    assert ".." not in name and "evil" not in name


def test_too_large_upload_is_refused(client, app_module, monkeypatch, fake_pipeline):
    monkeypatch.setitem(app_module.app.config, "MAX_CONTENT_LENGTH", 1024)
    r = post(client, image=(io.BytesIO(b"x" * 4096), "big.png"))
    assert r.status_code == 413
    assert fake_pipeline == []


def test_pipeline_failure_gives_a_clear_error(client, app_module, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("model file missing")

    monkeypatch.setattr(app_module, "analyze_post", broken)
    r = post(client, text="hello")
    assert r.status_code == 500
    assert r.get_json()["error"] == "Analysis failed: model file missing"
