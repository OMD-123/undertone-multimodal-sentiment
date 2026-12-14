"""Regression check on ordinary tweets: do the LLM judge / irony additions hurt (or help)
on held-out MVSA text labels? The text head is retrained WITHOUT the evaluated tweets.
MVSA has no 'mixed' label, so any MIXED prediction counts as an error here."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from learned_fusion import build_features
from llm_judge import judge_probs
from irony import irony_probs

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
d = np.load(os.path.join(HERE, "data", "mvsa_features.npz")); rb = np.load(os.path.join(HERE, "data", "mvsa_roberta.npz"))
agree = np.where(d["text_label"] == d["image_label"])[0]; y = d["text_label"]
tr, te = train_test_split(agree, test_size=N, stratify=y[agree], random_state=0)
X = build_features("text", d["txt_emb"], d["img_emb"], d["zs_probs"], d["cos"], d["sst_valence"], d["sst_conf"], rb["probs"], rb["emb"])
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=3000)).fit(X[tr], y[tr])
head = np.c_[m.predict_proba(X[te]), np.zeros(len(te))]
root = os.path.join(HERE, "data", "mvsa_single", "MVSA_Single", "data")
texts = [open(os.path.join(root, f"{d['ids'][i]}.txt"), encoding="utf-8", errors="ignore").read().strip() or "." for i in te]
t0 = time.time(); judge = np.array([judge_probs(t) for t in texts]); print(f"judge: {(time.time()-t0)/len(te):.2f}s per tweet", flush=True)
iro = irony_probs(texts); yt = y[te]
def ens(h, j): return 0.5 * h + 0.5 * j
def ens_mixed(h, j): return np.array([0, 0, 0, 1.0]) if np.argmax(j) == 3 else ens(h, j)
def flip(p, ir):
    p = p.copy()
    if ir >= 0.4 and p[2] > p[0]: p[0], p[2] = p[2], p[0]
    return p
M = {"trained head": lambda i: head[i], "LLM judge": lambda i: judge[i],
     "head + judge": lambda i: ens(head[i], judge[i]),
     "head + judge, MIXED allowed": lambda i: ens_mixed(head[i], judge[i]),
     "head + judge + irony flip": lambda i: flip(ens(head[i], judge[i]), iro[i])}
print(f"\n{len(te)} held-out tweets (majority {np.bincount(yt).max()/len(yt):.3f})")
for k, f in M.items():
    pred = np.array([int(np.argmax(f(i))) for i in range(len(te))])
    print(f"  {k:<32} acc={accuracy_score(yt, pred):.3f}  macroF1={f1_score(yt, pred, average='macro'):.3f}  MIXED predicted={np.mean(pred==3):.1%}")
np.savez(os.path.join(HERE, "challenge", "mvsa_combo_probs.npz"), head=head, judge=judge, irony=iro, y=yt)
