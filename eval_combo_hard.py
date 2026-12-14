"""Compares ways of combining the trained head, the LLM judge and the irony detector
on challenge/hard_cases.tsv. No weights are tuned: the combinations are fixed in advance."""
import os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import numpy as np
from pipeline import analyze_post
from llm_judge import judge_probs
from irony import irony_probs

NAMES = ["NEGATIVE", "NEUTRAL", "POSITIVE", "MIXED"]
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "challenge", "hard_cases.tsv"), encoding="utf-8") if l.strip()]
texts = [r[0] for r in rows]
head = np.array([[analyze_post(text=t, use_llm=False)["learned_probs"][k] for k in ("negative", "neutral", "positive")] + [0.0] for t in texts])
t0 = time.time(); judge = np.array([judge_probs(t) for t in texts]); per = (time.time() - t0) / len(texts)
iro = irony_probs(texts)
print(f"judge speed after warm-up: {per:.2f}s per text", flush=True)

def label(p): return NAMES[int(np.argmax(p))]
def ens(h, j): return 0.5 * h + 0.5 * j
def ens_mixed(h, j):
    p = ens(h, j)
    return np.array([0, 0, 0, 1.0]) if np.argmax(j) == 3 else p
def irony_flip(p, ir, tau=0.4):
    p = p.copy()
    if ir >= tau and p[2] > p[0]:
        p[0], p[2] = p[2], p[0]
    return p
methods = {
  "trained head only": lambda i: head[i],
  "LLM judge only": lambda i: judge[i],
  "head + judge (equal average)": lambda i: ens(head[i], judge[i]),
  "head + judge, judge may call MIXED": lambda i: ens_mixed(head[i], judge[i]),
  "head + judge + irony flip": lambda i: irony_flip(ens(head[i], judge[i]), iro[i]),
  "head + judge + irony flip, MIXED": lambda i: irony_flip(ens_mixed(head[i], judge[i]), iro[i]) if np.argmax(judge[i]) != 3 else np.array([0,0,0,1.0]),
}
for name, f in methods.items():
    out = [label(f(i)) for i in range(len(rows))]
    ok = [o in r[1].split(",") for o, r in zip(out, rows)]
    print(f"\n{name}: {sum(ok)}/{len(rows)}")
    print("   wrong: " + "; ".join(f"{texts[i][:34]!r}->{out[i]}" for i in range(len(rows)) if not ok[i]))
np.savez(os.path.join(HERE, "challenge", "hard_probs.npz"), head=head, judge=judge, irony=iro)
