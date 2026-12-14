"""Scores the LLM judge alone on the hard cases."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from llm_judge import judge_probs, LABELS
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "challenge", "hard_cases.tsv"), encoding="utf-8") if l.strip()]
t0 = time.time(); ok = 0
for text, expect, cat in rows:
    p = judge_probs(text)
    lab = LABELS[int(p.argmax())].upper()
    good = lab in expect.split(","); ok += good
    print(f"{'OK ' if good else 'BAD'} {lab:<9} (want {expect:<16}) " + " ".join(f"{n[:3]}={v:.2f}" for n, v in zip(LABELS, p)) + f"  {text[:50]}", flush=True)
print(f"\n{ok}/{len(rows)} correct  ({(time.time()-t0)/len(rows):.1f}s per text)")
