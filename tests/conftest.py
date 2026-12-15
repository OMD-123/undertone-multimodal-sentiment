"""Shared set-up for the tests.

    pytest              quick tests: the web API with the models replaced (seconds)
    pytest -m models    the real models on inputs from outside the datasets (minutes)
"""

import os
import sys
import types

import pytest
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SAMPLES = os.path.join(ROOT, "samples")


@pytest.fixture(scope="session")
def app_module(request):
    """The Flask app. When no selected test needs the models, the pipeline is
    swapped for a stub before import, which skips about a minute of loading
    torch and transformers."""
    needs_models = any(item.get_closest_marker("models") for item in request.session.items)
    if not needs_models and "pipeline" not in sys.modules:
        stub = types.ModuleType("pipeline")

        def analyze_post(*args, **kwargs):
            raise RuntimeError("the models are not loaded in the quick tests")

        stub.analyze_post = analyze_post
        sys.modules["pipeline"] = stub
    import app as module
    return module


@pytest.fixture()
def client(app_module):
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        yield c


@pytest.fixture(scope="session")
def sad_face(tmp_path_factory):
    """A crying face drawn here, so it cannot have been in any training set."""
    img = Image.new("RGB", (600, 600), (70, 80, 95))
    d = ImageDraw.Draw(img)
    d.ellipse((100, 100, 500, 500), fill=(230, 200, 60), outline=(40, 40, 40), width=8)
    d.ellipse((210, 230, 250, 290), fill=(40, 40, 40))
    d.ellipse((350, 230, 390, 290), fill=(40, 40, 40))
    d.arc((200, 360, 400, 500), start=200, end=340, fill=(40, 40, 40), width=10)
    for x in (230, 370):
        d.ellipse((x - 12, 300, x + 12, 340), fill=(90, 160, 230))
    path = tmp_path_factory.mktemp("img") / "sad_face.jpg"
    img.save(path, quality=90)
    return str(path)


def _plain_face(path, mouth):
    """A simple drawn face whose only expression is the mouth."""
    img = Image.new("RGB", (512, 512), (200, 205, 210))
    d = ImageDraw.Draw(img)
    d.ellipse((106, 70, 406, 450), fill=(225, 190, 160), outline=(90, 70, 60), width=5)
    d.ellipse((180, 200, 220, 230), fill=(50, 40, 40))
    d.ellipse((292, 200, 332, 230), fill=(50, 40, 40))
    d.line((170, 180, 230, 180), fill=(80, 60, 50), width=6)
    d.line((282, 180, 342, 180), fill=(80, 60, 50), width=6)
    d.line((256, 240, 246, 310), fill=(150, 110, 90), width=4)
    if mouth == "straight":
        d.line((206, 360, 306, 360), fill=(120, 60, 60), width=8)
    else:
        d.arc((196, 300, 316, 390), start=20, end=160, fill=(120, 60, 60), width=8)
    img.save(path)
    return str(path)


@pytest.fixture(scope="session")
def neutral_face(tmp_path_factory):
    return _plain_face(tmp_path_factory.mktemp("img") / "neutral_face.png", "straight")


@pytest.fixture(scope="session")
def smiling_face(tmp_path_factory):
    return _plain_face(tmp_path_factory.mktemp("img") / "smiling_face.png", "smile")


@pytest.fixture(scope="session")
def abstract_image(tmp_path_factory):
    """A large 4K picture of soft blue bands: no people, no scene, no feeling."""
    w, h = 3840, 2400
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        d.line([(0, y), (w, y)], fill=(int(150 - 60 * t), int(180 - 60 * t), int(215 - 40 * t)))
    for i, shade in enumerate([(110, 150, 200), (90, 130, 185), (140, 175, 210)]):
        d.ellipse((-800 + i * 900, 900 + i * 250, 2600 + i * 900, 3600 + i * 250), fill=shade)
    path = tmp_path_factory.mktemp("img") / "abstract.jpg"
    img.save(path, quality=88)
    return str(path)


@pytest.fixture(scope="session")
def not_an_image(tmp_path_factory):
    path = tmp_path_factory.mktemp("bad") / "notes.png"
    path.write_text("this is a text file with a picture's name")
    return str(path)
