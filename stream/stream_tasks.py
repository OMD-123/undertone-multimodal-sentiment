"""
Work that runs inside Dask workers. Kept in an importable module so each worker
process loads the Undertone models once and reuses them for every post.
"""

import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_lock = threading.Lock()
_analyze = None


def _pipeline():
    global _analyze
    if _analyze is None:
        with _lock:
            if _analyze is None:
                os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
                os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
                os.environ.setdefault("SENTIMENT_DEEP_TEXT", "0")
                sys.path.insert(0, os.path.join(HERE, "src"))
                import torch
                torch.set_num_threads(int(os.environ.get("UNDERTONE_TORCH_THREADS", "4")))
                from pipeline import analyze_post
                _analyze = analyze_post
    return _analyze


def warm_up():
    """Load every model once (call on each worker before the stream starts)."""
    t0 = time.time()
    run = _pipeline()
    run(text="warm up", image_path=os.path.join(HERE, "samples", "happy.png"), use_llm=False)
    return round(time.time() - t0, 1)


def _tone(v):
    return "positive" if v > 0.25 else "negative" if v < -0.25 else "neutral"


def analyse(ev):
    """One post in, one flat result row out."""
    run = _pipeline()
    started = time.time()
    try:
        r = run(ev.get("text") or None, ev.get("image_path"), ev.get("audio_path"), use_llm=False, post_id=ev["id"])
        error = (r.get("errors") or {})
        error = "; ".join(f"{k}: {v}" for k, v in error.items()) or None
    except Exception as exc:  # one bad post must not stop the stream
        r, error = {"label": "ERROR", "modalities": {}}, str(exc)

    mods = r.get("modalities") or {}
    readings = [_tone(m["valence"]) for m in mods.values() if m.get("confidence", 0) > 0]
    if r.get("voice"):
        readings.append(r["voice"]["label"].lower())
    conflict = "positive" in readings and "negative" in readings
    voice = r.get("voice") or {}
    finished = time.time()
    return {
        "id": ev["id"],
        "source_id": ev.get("source_id"),
        "ts": ev.get("ts"),
        "ingest_ts": ev.get("ingest_ts"),
        "processed_ts": finished,
        "latency_s": round(finished - ev.get("ingest_ts", started), 3),
        "compute_s": round(finished - started, 3),
        "text": (ev.get("text") or "")[:280],
        "has_image": bool(ev.get("image_path")),
        "has_audio": bool(ev.get("audio_path")),
        "label": r.get("label"),
        "valence": r.get("valence"),
        "confidence": r.get("confidence"),
        "incongruence": r.get("incongruence"),
        "sarcasm_likely": bool(r.get("sarcasm_likely")),
        "signals_conflict": conflict,
        "voice_label": voice.get("label"),
        "tone_conflict": voice.get("tone_conflict"),
        "fusion": r.get("fusion"),
        "gold_text": ev.get("gold_text"),
        "gold_image": ev.get("gold_image"),
        "error": error,
    }
