"""Positive-vs-negative only (neutral tweets left out) on the same 5 splits as train.py,
plus a 3-class probability-averaging ensemble. Labelled clearly: this is a different, easier task."""
import json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src"))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from learned_fusion import build_features

d = np.load(os.path.join(HERE, "data", "mvsa_features.npz")); rb = np.load(os.path.join(HERE, "data", "mvsa_roberta.npz"))
y = d["text_label"]; agree = np.where(d["text_label"] == d["image_label"])[0]
X = build_features("both", d["txt_emb"], d["img_emb"], d["zs_probs"], d["cos"], d["sst_valence"], d["sst_conf"], rb["probs"], rb["emb"])
res = {"2-class (pos vs neg)": [], "3-class LR": [], "3-class LR+MLP average": []}
for seed in [0, 1, 2, 3, 4]:
    # 2-class
    idx = agree[y[agree] != 1]
    tr, te = train_test_split(idx, test_size=0.2, stratify=y[idx], random_state=seed)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=3000)).fit(X[tr], y[tr])
    p = m.predict(X[te]); res["2-class (pos vs neg)"].append((accuracy_score(y[te], p), f1_score(y[te], p, average="macro"), np.bincount(y[te]).max() / len(te)))
    # 3-class with same split as train.py, LR vs LR+MLP average
    tr, te = train_test_split(agree, test_size=0.2, stratify=y[agree], random_state=seed)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=3000)).fit(X[tr], y[tr])
    mlp = make_pipeline(StandardScaler(), MLPClassifier((128,), alpha=1e-2, early_stopping=True, max_iter=300, random_state=seed)).fit(X[tr], y[tr])
    pl, pm = lr.predict_proba(X[te]), mlp.predict_proba(X[te])
    for name, pr in [("3-class LR", pl), ("3-class LR+MLP average", (pl + pm) / 2)]:
        p = pr.argmax(1); res[name].append((accuracy_score(y[te], p), f1_score(y[te], p, average="macro"), np.bincount(y[te]).max() / len(te)))
out = {}
for k, v in res.items():
    a = np.array(v); out[k] = {"accuracy_mean": a[:, 0].mean(), "accuracy_std": a[:, 0].std(), "macro_f1_mean": a[:, 1].mean(), "macro_f1_std": a[:, 1].std(), "majority": a[:, 2].mean()}
    print(f"{k:<26} acc {a[:,0].mean():.3f} +-{a[:,0].std():.3f}   macro-F1 {a[:,1].mean():.3f} +-{a[:,1].std():.3f}   (always-majority {a[:,2].mean():.3f})")
json.dump(out, open(os.path.join(HERE, "results", "binary_and_ensemble.json"), "w"), indent=2)
