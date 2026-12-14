"""
Fits the final text / image / text+image heads on ALL agreeing MVSA tweets and
saves them to models/fusion_heads.joblib for the pipeline to use.

The regularisation strength is chosen by 5-fold cross-validation on the same
data. Held-out accuracy numbers come from train.py (repeated splits); the
cross-validated figure printed here is only a sanity check.

    python train_final.py
"""

import os
import sys
import warnings

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from learned_fusion import MODEL_PATH, build_features  # noqa: E402

d = np.load(os.path.join(HERE, "data", "mvsa_features.npz"))
rb = np.load(os.path.join(HERE, "data", "mvsa_roberta.npz"))
agree = d["text_label"] == d["image_label"]
y = d["text_label"][agree]

heads = {"v2": True, "n_train": int(agree.sum())}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for kind in ["text", "image", "both"]:
    X = build_features(kind, d["txt_emb"], d["img_emb"], d["zs_probs"], d["cos"],
                       d["sst_valence"], d["sst_conf"], rb["probs"], rb["emb"])[agree]
    search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 1.0]},
        scoring="f1_macro", cv=cv)
    search.fit(X, y)
    heads[kind] = search.best_estimator_
    print(f"{kind:<6} best C={search.best_params_['logisticregression__C']}  "
          f"5-fold CV macro-F1={search.best_score_:.3f}")

os.makedirs(os.path.dirname(os.path.abspath(MODEL_PATH)), exist_ok=True)
joblib.dump(heads, MODEL_PATH)
print("saved", os.path.abspath(MODEL_PATH))
