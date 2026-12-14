"""Scores the text path of the pipeline on challenge/hard_cases.tsv.
Expected labels may list several acceptable answers (comma separated).
    python eval_hard.py [--llm]
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from pipeline import analyze_post

rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "challenge", "hard_cases.tsv"), encoding="utf-8") if l.strip()]
ok = 0
by_cat = {}
for text, expect, cat in rows:
    r = analyze_post(text=text, use_llm=False)
    good = r["label"] in expect.split(",")
    ok += good
    by_cat[cat] = good
    probs = r.get("learned_probs") or {}
    p = " ".join(f"{k[:3]}={v:.2f}" for k, v in probs.items())
    print(f"{'OK ' if good else 'BAD'} {r['label']:<9} (want {expect:<16}) {p:<28} {text[:58]}")
print(f"\n{ok}/{len(rows)} correct")
