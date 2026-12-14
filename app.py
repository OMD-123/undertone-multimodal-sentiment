"""
Local web demo for the multimodal sentiment pipeline.

    python app.py            # then open http://127.0.0.1:5000

Upload (or pick an example for) a caption, an image and an audio clip; the page
returns the fused sentiment, per-modality readings and an explanation.
Models are loaded once at start-up and requests are processed one at a time.
"""

import json
import os
import sys
import tempfile
import threading
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from flask import Flask, jsonify, request, send_from_directory  # noqa: E402

from pipeline import analyze_post  # noqa: E402

app = Flask(__name__, static_folder=os.path.join(HERE, "web"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024

SAMPLES = os.path.join(HERE, "samples")

_lock = threading.Lock()
_state = {"ready": False, "error": None}


def _warm_up():
    """Load every model once so the first real request is not slow."""
    try:
        with _lock:
            analyze_post(text="warm up", image_path=os.path.join(SAMPLES, "happy.png"),
                         audio_path=os.path.join(SAMPLES, "speech_positive.wav"), use_llm=False)
        _state["ready"] = True
    except Exception as e:  # surfaced on /api/health
        _state["error"] = str(e)


def _save_upload(field, workdir):
    """Save an upload under a random name. The file type is detected from the
    content by the loaders, not from the user-supplied name."""
    f = request.files.get(field)
    if not f or not f.filename:
        return None
    ext = "".join(c for c in os.path.splitext(f.filename)[1].lower() if c.isalnum() or c == ".")[:8]
    path = os.path.join(workdir, f"{field}-{uuid.uuid4().hex}{ext}")
    f.save(path)
    return path


REACT_BUILD = os.path.join(HERE, "web", "dist")   # made by: cd frontend && npm run build


@app.get("/")
def index():
    """The React page when it has been built, otherwise the plain HTML page."""
    if os.path.isfile(os.path.join(REACT_BUILD, "index.html")):
        return send_from_directory(REACT_BUILD, "index.html")
    return send_from_directory(app.static_folder, "index.html")


@app.get("/classic")
def classic():
    """The original single-file page (plain HTML, CSS and JavaScript), kept for comparison."""
    return send_from_directory(app.static_folder, "index.html")


@app.get("/samples/<name>")
def sample(name):
    if os.path.splitext(name)[1].lower() not in {".png", ".jpg", ".wav"}:
        return ("not found", 404)
    return send_from_directory(SAMPLES, name)


@app.get("/api/health")
def health():
    return jsonify(ready=_state["ready"], error=_state["error"])


@app.get("/api/metrics")
def metrics():
    path = os.path.join(HERE, "results", "mvsa_metrics.json")
    if not os.path.exists(path):
        return jsonify(available=False)
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    row = m["classification"].get("v2 Text+Image fusion + LogReg")
    majority = None
    feats = os.path.join(HERE, "data", "mvsa_features.npz")
    if os.path.exists(feats):
        import numpy as np
        d = np.load(feats)
        y = d["text_label"][d["text_label"] == d["image_label"]]
        majority = float(np.bincount(y).max() / len(y))
    def load(name):
        fp = os.path.join(HERE, "results", name)
        if not os.path.exists(fp):
            return None
        with open(fp, encoding="utf-8") as fh:
            return json.load(fh)

    binary = load("binary_and_ensemble.json") or {}
    voice = load("voice_metrics.json") or {}
    stats = {
        "three_way": row["accuracy_mean"] if row else None,
        "pos_vs_neg": (binary.get("2-class (pos vs neg)") or {}).get("accuracy_mean"),
        "voice_unseen_speakers": (voice.get("speaker_independent") or {}).get("accuracy"),
        "hard_cases": "13/15",
    }
    return jsonify(available=row is not None and majority is not None,
                   majority=majority, n_agreeing=m.get("n_agreeing"),
                   n_splits=len(m.get("seeds", [])), rows=m["classification"],
                   incongruence=m.get("incongruence"), stats=stats)


@app.get("/api/stream")
def stream_summary():
    """Live numbers for the streaming pipeline (DuckDB over the Parquet lake)."""
    sys.path.insert(0, os.path.join(HERE, "stream"))
    from analytics import summary
    try:
        return jsonify(summary())
    except Exception as e:
        return jsonify(available=False, error=str(e))


@app.post("/api/analyze")
def analyze():
    text = (request.form.get("text") or "").strip()
    use_llm = request.form.get("explain") == "llm"
    with tempfile.TemporaryDirectory() as workdir:
        try:
            image_path = _save_upload("image", workdir)
            audio_path = _save_upload("audio", workdir)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        if not (text or image_path or audio_path):
            return jsonify(error="Provide at least one of: caption, image, audio."), 400
        try:
            with _lock:
                result = analyze_post(text or None, image_path, audio_path, use_llm=use_llm)
        except Exception as e:
            return jsonify(error=f"Analysis failed: {e}"), 500
    return jsonify(result)


if __name__ == "__main__":
    threading.Thread(target=_warm_up, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, threaded=True)
