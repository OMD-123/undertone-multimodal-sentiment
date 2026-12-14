"""
Trains and evaluates learned fusion heads on MVSA-Single (agreeing-label tweets
only) with all encoders frozen, and compares them with the pretrained
baselines and the hand-set rule fusion. Also evaluates the incongruence score
on ALL tweets, using text/image label disagreement as ground truth.

    python extract_features.py   # once
    python train.py
"""

import json
import os
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from fusion import fuse  # noqa: E402
from text_model import ModalityResult  # noqa: E402

NAMES = ["negative", "neutral", "positive"]
SEEDS = [0, 1, 2, 3, 4]

d = np.load(os.path.join(HERE, "data", "mvsa_features.npz"))
text_y, image_y = d["text_label"], d["image_label"]
img, txt, zs = d["img_emb"], d["txt_emb"], d["zs_probs"]
sv, sc, cos = d["sst_valence"], d["sst_conf"], d["cos"]

from learned_fusion import build_features, image_scalars  # noqa: E402

img_val, img_conf = image_scalars(zs)
align = np.clip((cos - 0.10) / 0.30, 0, 1)


def to_label(v, band):
    return np.where(v > band, 2, np.where(v < -band, 0, 1))


def best_band(v, y):
    grid = np.linspace(0, 0.95, 20)
    return grid[int(np.argmax([f1_score(y, to_label(v, b), average="macro") for b in grid]))]


def rule_fusion_labels(idx):
    out = []
    for i in idx:
        res = [ModalityResult("text", float(sv[i]), float(sc[i]), "", {}),
               ModalityResult("image", float(img_val[i]), float(img_conf[i]), "", {})]
        f = fuse(res, float(align[i]))
        out.append(0 if f.label == "NEGATIVE" else 2 if f.label == "POSITIVE" else 1)
    return np.array(out)


rb = np.load(os.path.join(HERE, "data", "mvsa_roberta.npz"))
rp, re_ = rb["probs"], rb["emb"]


def feats(kind, v2=False):
    if v2:
        return build_features(kind, txt, img, zs, cos, sv, sc, rp, re_)
    return build_features(kind, txt, img, zs, cos, sv, sc)


agree = text_y == image_y
idx_all = np.where(agree)[0]
y_all = text_y[idx_all]
print(f"agreeing tweets: {len(idx_all)}  "
      + "  ".join(f"{NAMES[k]}={int((y_all == k).sum())}" for k in range(3)))
print(f"majority-class accuracy: {np.bincount(y_all).max() / len(y_all):.3f}\n")

results = {}


def record(name, y_true, y_pred):
    results.setdefault(name, []).append(
        (accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")))


for seed in SEEDS:
    tr, te = train_test_split(idx_all, test_size=0.2, stratify=y_all, random_state=seed)
    tr, va = train_test_split(tr, test_size=0.125, stratify=text_y[tr], random_state=seed)
    ytr, yva, yte = text_y[tr], text_y[va], text_y[te]

    b = best_band(sv[va], yva)
    record("Text only, SST-2 zero-shot", yte, to_label(sv[te], b))
    b = best_band(img_val[va], yva)
    record("Image only, CLIP zero-shot", yte, to_label(img_val[te], b))
    record("Rule-based fusion (hand-set)", yte, rule_fusion_labels(te))

    record("Text only, tweet-RoBERTa zero-shot", yte, rp[te].argmax(1))

    for kind, v2, tag in [("text", False, "Text embeddings + LogReg"),
                          ("image", False, "Image embeddings + LogReg"),
                          ("both", False, "Text+Image fusion + LogReg"),
                          ("text", True, "v2 Text (tweet-RoBERTa) + LogReg"),
                          ("both", True, "v2 Text+Image fusion + LogReg")]:
        X = feats(kind, v2)
        best = (-1, None)
        for C in [0.003, 0.01, 0.03, 0.1, 1.0]:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            m.fit(X[tr], ytr)
            s = f1_score(yva, m.predict(X[va]), average="macro")
            if s > best[0]:
                best = (s, C)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=2000))
        m.fit(X[np.r_[tr, va]], text_y[np.r_[tr, va]])
        record(tag, yte, m.predict(X[te]))

    X = feats("both", True)
    mlp = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True,
        validation_fraction=0.15, max_iter=300, random_state=seed))
    mlp.fit(X[np.r_[tr, va]], text_y[np.r_[tr, va]])
    record("v2 Text+Image fusion + MLP", yte, mlp.predict(X[te]))

print(f"{'Model':<34}{'Accuracy':>16}{'Macro-F1':>16}")
summary = {}
for name, vals in results.items():
    a, f = np.array(vals).T
    summary[name] = {"accuracy_mean": a.mean(), "accuracy_std": a.std(),
                     "macro_f1_mean": f.mean(), "macro_f1_std": f.std()}
    print(f"{name:<34}{a.mean():>9.3f} ±{a.std():.3f}{f.mean():>9.3f} ±{f.std():.3f}")

# ---------- incongruence evaluation on ALL tweets ----------
print("\nIncongruence score vs. text/image label disagreement (all tweets)")
inc = []
for i in range(len(sv)):
    res = [ModalityResult("text", float(sv[i]), float(sc[i]), "", {}),
           ModalityResult("image", float(img_val[i]), float(img_conf[i]), "", {})]
    inc.append(fuse(res, float(align[i])).incongruence)
inc = np.array(inc)

disagree = (text_y != image_y).astype(int)
opposite = ((text_y == 0) & (image_y == 2)) | ((text_y == 2) & (image_y == 0))
mask_opp = opposite | agree  # opposite-polarity pairs vs agreeing pairs only

X = feats("both", True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
learned = cross_val_predict(
    make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
    X, disagree, cv=cv, method="predict_proba")[:, 1]
learned_opp = cross_val_predict(
    make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
    X[mask_opp], opposite[mask_opp].astype(int), cv=cv, method="predict_proba")[:, 1]

inc_res = {
    "n_tweets": int(len(sv)), "disagree_rate": float(disagree.mean()),
    "auc_rule_any_disagreement": roc_auc_score(disagree, inc),
    "auc_rule_opposite_polarity": roc_auc_score(opposite[mask_opp], inc[mask_opp]),
    "auc_clip_misalignment_only": roc_auc_score(disagree, 1 - align),
    "auc_learned_any_disagreement": roc_auc_score(disagree, learned),
    "auc_learned_opposite_polarity": roc_auc_score(opposite[mask_opp], learned_opp),
}
for k, v in inc_res.items():
    print(f"  {k:<34}{v:.3f}" if isinstance(v, float) else f"  {k:<34}{v}")
print("  (AUC 0.5 = chance, 1.0 = perfect)")

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "mvsa_metrics.json"), "w") as f:
    json.dump({"classification": summary, "incongruence": inc_res,
               "n_agreeing": int(len(idx_all)), "seeds": SEEDS}, f, indent=2)
print("\nsaved results/mvsa_metrics.json")
