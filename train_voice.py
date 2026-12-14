"""
Trains the voice-tone classifier (negative / neutral / positive) on the features from
extract_voice.py and evaluates it two honest ways:

  1. Speaker-independent: 5-fold cross-validation where no speaker appears in both
     train and test (regularisation chosen on the training speakers only).
  2. Cross-corpus: train on three collections, test on the fourth (a different
     recording setup, speakers and language material), the closest proxy for real use.

Then fits the final model on everything and saves models/voice_head.joblib.
"""

import json
import os
import warnings

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "data", "voice_features.npz"))
X, y, ds, spk = d["feat"], d["label"], d["dataset"], d["speaker"]
NAMES = ["negative", "neutral", "positive"]
print(f"{len(y)} clips, {len(set(spk))} speakers; "
      + ", ".join(f"{n}={int((y == i).sum())}" for i, n in enumerate(NAMES)))
print(f"majority-class accuracy {np.bincount(y).max() / len(y):.3f}\n")

GRID = {"logisticregression__C": [0.003, 0.03, 0.3]}


def model_search(inner_groups):
    return GridSearchCV(
        make_pipeline(StandardScaler(), PCA(256, random_state=0), LogisticRegression(max_iter=500, class_weight="balanced")),
        GRID, scoring="f1_macro", cv=GroupKFold(3))


# 1. speaker-independent CV
pred = np.zeros_like(y)
for tr, te in GroupKFold(5).split(X, y, spk):
    s = model_search(None).fit(X[tr], y[tr], groups=spk[tr])
    pred[te] = s.predict(X[te])
acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
print(f"speaker-independent 5-fold: accuracy {acc:.3f}  macro-F1 {f1:.3f}")
print("confusion (rows true, cols predicted: neg/neu/pos):\n", confusion_matrix(y, pred))

# 2. leave-one-corpus-out
cross = {}
print("\nleave-one-corpus-out:")
for held in sorted(set(ds)):
    te, tr = ds == held, ds != held
    s = model_search(None).fit(X[tr], y[tr], groups=spk[tr])
    p = s.predict(X[te])
    cross[held] = {"accuracy": accuracy_score(y[te], p), "macro_f1": f1_score(y[te], p, average="macro"),
                   "n": int(te.sum()), "majority": float(np.bincount(y[te]).max() / te.sum())}
    print(f"  held out {held:<8} n={te.sum():<5} accuracy {cross[held]['accuracy']:.3f}  "
          f"macro-F1 {cross[held]['macro_f1']:.3f}  (majority {cross[held]['majority']:.3f})")

# final model on everything
final = model_search(None).fit(X, y, groups=spk)
os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
joblib.dump({"model": final.best_estimator_, "classes": NAMES, "layers": [3, 6, 9, 12]},
            os.path.join(HERE, "models", "voice_head.joblib"))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump({"speaker_independent": {"accuracy": acc, "macro_f1": f1}, "cross_corpus": cross,
           "majority": float(np.bincount(y).max() / len(y)), "n_clips": int(len(y)),
           "n_speakers": int(len(set(spk)))}, open(os.path.join(HERE, "results", "voice_metrics.json"), "w"), indent=2)
print("\nsaved models/voice_head.joblib and results/voice_metrics.json")
