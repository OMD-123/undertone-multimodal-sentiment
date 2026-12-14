"""
Runs the end-to-end pipeline on a set of scenarios built from samples/.
Run `python make_samples.py` first if samples/ is empty.

    python demo.py            # with LLM explanations
    python demo.py --no-llm   # template explanations only (faster)
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from pipeline import analyze_post  # noqa: E402
from text_model import analyze_text  # noqa: E402

S = lambda name: os.path.join(HERE, "samples", name)  # noqa: E731

SCENARIOS = [
    ("Congruent positive (all three agree)",
     dict(text="What a beautiful sunny day, I am so happy!", image_path=S("happy.png"),
          audio_path=S("speech_positive.wav"))),
    ("Congruent negative (all three agree)",
     dict(text="This is awful, I am furious about it.", image_path=S("sad.png"),
          audio_path=S("speech_negative.wav"))),
    ("Sarcasm (positive words, gloomy image, same words spoken)",
     dict(text="Oh great, another delay. Just what I needed. Wonderful.", image_path=S("sad.png"),
          audio_path=S("speech_sarcastic.wav"))),
    ("Misleading caption (cheerful caption, gloomy image, no audio)",
     dict(text="Best day ever, living the dream!", image_path=S("sad.png"))),
    ("Text only",
     dict(text="I love this phone, the battery lasts forever.")),
    ("Image only",
     dict(image_path=S("happy.png"))),
    ("Audio only (speech)",
     dict(audio_path=S("speech_negative.wav"))),
    ("Audio only (no speech, just a tone)",
     dict(audio_path=S("calm.wav"))),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    for title, post in SCENARIOS:
        r = analyze_post(use_llm=not args.no_llm, **post)
        base = ""
        if post.get("text"):
            b = analyze_text(post["text"])
            base = f"  text-only baseline: {b.raw_label} ({b.valence:+.2f})"
        print("=" * 78)
        print(title)
        print(f"  fused: {r['label']:<8} valence={r['valence']:+.2f} conf={r['confidence']:.2f} "
              f"incongruence={r['incongruence']:.2f} sarcasm={'YES' if r['sarcasm_likely'] else 'no'}")
        if base:
            print(base)
        print("  weights:", r["weights"])
        if r.get("audio_transcript"):
            print("  transcript:", r["audio_transcript"])
        print(f"  why [{r['explanation']['source']}]: {r['explanation']['explanation']}")
        print(f"  latency: {r['latency_s']}s")


if __name__ == "__main__":
    main()
