"""Evaluates the irony detector on TweetEval irony (val picks the threshold, test reports)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from irony import irony_probs

D = os.path.join(HERE, "challenge", "tweeteval_irony")
rd = lambda n: [l.rstrip("\n") for l in open(os.path.join(D, n), encoding="utf-8")]
vt, vy = rd("val_text.txt"), np.array(rd("val_labels.txt"), dtype=int)
tt, ty = rd("test_text.txt"), np.array(rd("test_labels.txt"), dtype=int)
pv, pt = irony_probs(vt), irony_probs(tt)
grid = np.linspace(0.05, 0.95, 19)
best = grid[int(np.argmax([f1_score(vy, pv >= g) for g in grid]))]
print(f"threshold chosen on val: {best:.2f}")
print(f"TEST  n={len(ty)}  AUC={roc_auc_score(ty, pt):.3f}  acc={accuracy_score(ty, pt >= best):.3f}  F1(irony)={f1_score(ty, pt >= best):.3f}  base rate={ty.mean():.3f}")
np.save(os.path.join(D, "val_probs.npy"), pv); np.save(os.path.join(D, "test_probs.npy"), pt)
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "challenge", "hard_cases.tsv"), encoding="utf-8") if l.strip()]
pp = irony_probs([r[0] for r in rows])
print("\nirony probability on the 15 hard cases:")
for r, p in zip(rows, pp):
    print(f"  {p:.2f}  {'IRONIC' if p >= best else '      '}  [{r[2]:<17}] {r[0][:60]}")
