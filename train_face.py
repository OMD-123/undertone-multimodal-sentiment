"""
Trains the face expression reader and measures it.

    python extract_faces.py     # once: data/face_features.npz and data/face_crops.npz
    python train_face.py        # -> models/face_head.joblib, results/face_metrics.json

Why: the picture classifier was trained on tweet pictures (MVSA), where close-up
faces are rare, so a calm, expressionless face was often called negative.

What is trained: a logistic regression on CLIP image embeddings, with three
classes (negative, neutral, positive) from AffectNet expressions.

How it is used (src/face_reader.py): only for close-ups, decided by the face
finder (face size) or, when no face is found, a zero-shot face check. The face
reading is then blended with the normal picture classifier.

How the settings are chosen, honestly:
  * the face classifier's C on the AffectNet validation split;
  * the face-check threshold, minimum face size and blend weight on the
    AffectNet validation split and one half of the MVSA tweet pictures, by
    this rule: the best macro-F1 on validation faces while losing at most
    one point of accuracy on the tweet tuning half;
  * the AffectNet test split and the other MVSA half are used once, for the
    reported numbers.
"""

import itertools
import json
import os
import sys

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))

from face_reader import FACE_PROMPTS, OTHER_PROMPTS, face_check_scores, use_face_reader  # noqa: E402
from image_model import _get_clip, text_embeddings  # noqa: E402
from learned_fusion import CLASS_NAMES, build_features, image_scalars  # noqa: E402

FEATURES = os.path.join(HERE, "data", "face_features.npz")
CROPS = os.path.join(HERE, "data", "face_crops.npz")
MVSA = os.path.join(HERE, "data", "mvsa_features.npz")
OUT_MODEL = os.path.join(HERE, "models", "face_head.joblib")
OUT_METRICS = os.path.join(HERE, "results", "face_metrics.json")
MAX_TWEET_LOSS = 0.01


def report(name, y, pred):
    acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    rec = classification_report(y, pred, labels=[0, 1, 2], target_names=CLASS_NAMES,
                                output_dict=True, zero_division=0)
    print(f"  {name:42s} acc {acc:.3f}  macro-F1 {f1:.3f}  neutral recall {rec['NEUTRAL']['recall']:.3f}")
    return {"accuracy": round(acc, 4), "macro_f1": round(f1, 4),
            "recall": {c: round(rec[c]["recall"], 4) for c in CLASS_NAMES},
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


def new_head(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def blended(p_picture, p_face_whole, p_face_crop, found, size, check, thr, min_face, w):
    use, close_up = use_face_reader(found, size, check, thr, min_face)
    p_face = np.where(close_up[:, None], p_face_crop, p_face_whole)
    return np.where(use[:, None], w * p_face + (1 - w) * p_picture, p_picture).argmax(1), use


def main():
    d, c, m = np.load(FEATURES), np.load(CROPS), np.load(MVSA)
    X, zs, y, split = d["img_emb"].astype(np.float64), d["zs_probs"].astype(np.float64), d["label"], d["split"]
    tr = split == "train"
    ai = c["aff_index"]                      # AffectNet validation + test rows, in crops order
    a_split, ya = split[ai], y[ai]
    va, te = a_split == "valid", a_split == "test"
    a_whole = X[ai]
    a_crop = np.where(c["aff_found"][:, None], c["aff_crop"], a_whole).astype(np.float64)
    m_crop = np.where(c["mvsa_found"][:, None], c["mvsa_crop"], m["img_emb"]).astype(np.float64)
    print({"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum()), "tweet pictures": len(m["ids"])})

    picture_head = joblib.load(os.path.join(HERE, "models", "fusion_heads.joblib"))["image"]

    def picture_probs(emb, z):
        n = len(emb)
        zero = np.zeros(n)
        return picture_head.predict_proba(build_features("image", np.zeros((n, 512)), emb, z, zero, zero, zero))

    model, _ = _get_clip()
    t = text_embeddings(FACE_PROMPTS + OTHER_PROMPTS).numpy().astype(np.float64)
    scale = model.logit_scale.exp().item()
    a_check = face_check_scores(a_whole, t, scale, len(FACE_PROMPTS))
    m_check = face_check_scores(m["img_emb"], t, scale, len(FACE_PROMPTS))
    a_pic = picture_probs(a_whole, zs[ai])

    ym = m["image_label"]
    Xm = build_features("image", m["txt_emb"], m["img_emb"], m["zs_probs"], m["cos"], m["sst_valence"], m["sst_conf"])
    m_pic = cross_val_predict(clone(picture_head), Xm, ym, method="predict_proba",
                              cv=StratifiedKFold(5, shuffle=True, random_state=0))
    order = np.random.default_rng(1).permutation(len(ym))
    tune, rep = order[: len(ym) // 2], order[len(ym) // 2:]

    # 1. face classifier: C on validation faces (whole AffectNet crops, as trained)
    best_c = max((0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0),
                 key=lambda C: f1_score(ya[va], new_head(C).fit(X[tr], y[tr]).predict(a_whole[va]), average="macro"))
    head = new_head(best_c).fit(X[tr], y[tr])
    print(f"face classifier C = {best_c}")

    # 2. when and how much to use it, by the rule in the docstring
    a_fw, a_fc = head.predict_proba(a_whole), head.predict_proba(a_crop)
    m_fw, m_fc = head.predict_proba(m["img_emb"]), head.predict_proba(m_crop)
    base = accuracy_score(ym[tune], m_pic[tune].argmax(1))
    best = None
    for thr, min_face, w in itertools.product((0.64, 0.8, 0.9), (0.03, 0.1, 0.15, 0.2, 0.3),
                                              np.round(np.arange(0.2, 0.91, 0.1), 2)):
        pa, _ = blended(a_pic[va], a_fw[va], a_fc[va], c["aff_found"][va], c["aff_frac"][va], a_check[va], thr, min_face, w)
        pm, _ = blended(m_pic[tune], m_fw[tune], m_fc[tune], c["mvsa_found"][tune], c["mvsa_frac"][tune],
                        m_check[tune], thr, min_face, w)
        loss = base - accuracy_score(ym[tune], pm)
        f1 = f1_score(ya[va], pa, average="macro")
        if loss <= MAX_TWEET_LOSS and (best is None or f1 > best[0] + 1e-9):
            best = (f1, thr, min_face, float(w), loss)
    _, thr, min_face, w, loss = best
    print(f"chosen: face check >= {thr}, face size >= {min_face}, face weight {w} "
          f"(validation macro-F1 {best[0]:.3f}, tweet tuning loss {loss:+.3f})")

    # 3. the numbers, on data not used for any choice
    metrics = {"data": "AffectNet (Kaggle fatihkgg/affectnet-yolo-format), Surprise excluded; "
                       "MVSA-Single tweet pictures",
               "settings": {"C": best_c, "face_check_threshold": thr, "min_face_size": min_face,
                            "face_weight": w, "max_tweet_loss_allowed": MAX_TWEET_LOSS}}
    print("\nAffectNet test faces")
    after_a, used_a = blended(a_pic[te], a_fw[te], a_fc[te], c["aff_found"][te], c["aff_frac"][te],
                              a_check[te], thr, min_face, w)
    val, _ = image_scalars(zs[ai][te])
    metrics["faces_test"] = {
        "n": int(te.sum()),
        "before: zero-shot picture reader": report("before: zero-shot picture reader", ya[te],
                                                   np.where(val > 0.15, 2, np.where(val < -0.15, 0, 1))),
        "before: trained picture classifier": report("before: trained picture classifier", ya[te], a_pic[te].argmax(1)),
        "after": report("after", ya[te], after_a),
        "face_reader_used_on": round(float(used_a.mean()), 4),
    }
    print("\nMVSA tweet pictures, held-out half")
    after_m, used_m = blended(m_pic[rep], m_fw[rep], m_fc[rep], c["mvsa_found"][rep], c["mvsa_frac"][rep],
                              m_check[rep], thr, min_face, w)
    metrics["tweet_pictures_heldout_half"] = {
        "n": len(rep),
        "before": report("before", ym[rep], m_pic[rep].argmax(1)),
        "after": report("after", ym[rep], after_m),
        "face_reader_used_on": round(float(used_m.mean()), 4),
    }
    print(f"  face reader used on {used_a.mean():.1%} of test faces and {used_m.mean():.1%} of tweet pictures")

    # 4. save: refit the face classifier on train + validation with the chosen C
    keep = split != "test"
    head = new_head(best_c).fit(X[keep], y[keep])
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    joblib.dump({"head": head, "threshold": thr, "min_face": min_face, "blend_weight": w,
                 "face_prompts": FACE_PROMPTS, "other_prompts": OTHER_PROMPTS}, OUT_MODEL)
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\nsaved", OUT_MODEL, "and", OUT_METRICS)


if __name__ == "__main__":
    main()
