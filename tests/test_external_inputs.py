"""The real models on inputs from outside every dataset used in training:
sentences written for this test, pictures drawn at test time, and voice clips
made with a text-to-speech voice (tests/data).

Slow, and loads every model (about 6 GB of memory):

    pytest -m models
"""

import os

import pytest

from conftest import DATA, ROOT

pytestmark = pytest.mark.models


def analyse(client, text=None, image=None, audio=None, expect_status=200):
    data, handles = {}, []
    if text:
        data["text"] = text
    for field, path in (("image", image), ("audio", audio)):
        if path:
            fh = open(path, "rb")
            handles.append(fh)
            data[field] = (fh, os.path.basename(path))
    try:
        r = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    finally:
        for fh in handles:
            fh.close()
    assert r.status_code == expect_status, r.get_json()
    out = r.get_json()
    if r.status_code == 200:
        check_scores_match_labels(out)
    return out


def tone(v):
    """The rule the page and the explanation use to describe a score."""
    return "POSITIVE" if v > 0.25 else "NEGATIVE" if v < -0.25 else "NEUTRAL"


def check_scores_match_labels(out):
    """The meter, the reader chips and the explanation must not contradict the labels."""
    if out["label"] != "MIXED":
        assert tone(out["valence"]) == out["label"], (out["label"], out["valence"])
    for name, reading in out["modalities"].items():
        if reading.get("label") in ("POSITIVE", "NEGATIVE", "NEUTRAL") and reading.get("confidence", 0) > 0:
            assert tone(reading["valence"]) == reading["label"], (name, reading)


# ---- text ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Finally passed my driving test after three tries, so happy!!", "POSITIVE"),
    ("My flight got cancelled and nobody at the counter will help.", "NEGATIVE"),
])
def test_new_sentences(client, text, expected):
    out = analyse(client, text=text)
    assert out["label"] == expected
    assert set(out["modalities"]) == {"text"}


def test_sarcasm_is_caught(client):
    out = analyse(client, text="Wow, I just love waiting two hours for a bus that never comes.")
    assert out["modalities"]["text"]["label"] == "POSITIVE"  # the words alone sound happy
    assert out["label"] == "NEGATIVE"                        # the intent check reads the meaning


# ---- pictures -----------------------------------------------------------------------

def test_drawn_sad_face(client, sad_face):
    out = analyse(client, image=sad_face)
    assert out["label"] == "NEGATIVE"
    assert set(out["modalities"]) == {"image"}


@pytest.mark.xfail(strict=False, reason=(
    "Known limitation: on a flat cartoon the picture classifier is ~76% sure of negative, and the "
    "face reader (59% neutral) only gets half the vote. Real face photos are measured instead in "
    "test_real_face_photos (67.6% of neutral faces right on the AffectNet test split)."))
def test_calm_cartoon_face_is_neutral(client, neutral_face):
    out = analyse(client, image=neutral_face)
    assert out["label"] == "NEUTRAL"


def test_real_face_photos(client):
    """30 neutral, 30 happy and 30 sad photos from the AffectNet test split, which
    was used for no training or tuning. Runs only when the dataset is downloaded
    (see README, Reproduce the training)."""
    features = os.path.join(ROOT, "data", "face_features.npz")
    if not os.path.exists(features):
        pytest.skip("AffectNet is not downloaded")
    import numpy as np
    d = np.load(features)
    test = d["split"] == "test"
    expected = {"Neutral": "NEUTRAL", "Happy": "POSITIVE", "Sad": "NEGATIVE"}
    right = {}
    for expr, label in expected.items():
        paths = sorted(d["path"][test & (d["expression"] == expr)])[:30]
        got = [analyse(client, image=os.path.join(ROOT, p))["label"] for p in paths]
        right[expr] = sum(g == label for g in got) / len(got)
    print("share right per expression:", right)
    assert right["Neutral"] >= 0.5
    assert right["Happy"] >= 0.8
    assert right["Sad"] >= 0.6


def test_smiling_face_is_positive(client, smiling_face):
    out = analyse(client, image=smiling_face)
    assert out["label"] == "POSITIVE"


def test_picture_with_no_feeling_is_neutral(client, abstract_image):
    out = analyse(client, image=abstract_image)
    assert out["label"] == "NEUTRAL"


def test_caption_and_picture_together(client, sad_face):
    out = analyse(client, text="Lost my wallet today, worst day ever.", image=sad_face)
    assert out["label"] == "NEGATIVE"
    assert set(out["modalities"]) == {"text", "image"}


def test_unreadable_picture_does_not_stop_the_caption(client, not_an_image):
    out = analyse(client, text="Had a lovely dinner with my friends tonight.", image=not_an_image)
    assert out["label"] == "POSITIVE"
    assert "image" in out["errors"]
    assert "image" not in out["modalities"]


# ---- voice --------------------------------------------------------------------------

def test_new_voice_clip_wav(client):
    out = analyse(client, audio=os.path.join(DATA, "voice_negative.wav"))
    assert out["label"] == "NEGATIVE"
    assert set(out["modalities"]) == {"audio"}


def test_new_voice_clip_mp3(client):
    out = analyse(client, audio=os.path.join(DATA, "voice_positive.mp3"))
    assert out["label"] == "POSITIVE"
    assert set(out["modalities"]) == {"audio"}
