"""
Shared feature construction and loading for the trained fusion heads.

Training (train.py, train_final.py) and inference (pipeline.py) both build
features through this module so the two cannot drift apart.

Three heads are trained, one per available-modality combination:
  text   : caption CLIP embedding + SST-2 valence/confidence
  image  : image CLIP embedding + zero-shot sentiment features
  both   : text and image embeddings, their product and absolute difference,
           plus all scalar features and the caption/image cosine similarity
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "..", "models", "fusion_heads.joblib")

N_POS, N_NEG = 3, 3  # number of positive / negative prompts in image_model
CLASS_NAMES = ["NEGATIVE", "NEUTRAL", "POSITIVE"]


def image_scalars(zs):
    """Zero-shot image valence and confidence from the 7 prompt probabilities."""
    zs = np.atleast_2d(zs)
    pos = zs[:, :N_POS].sum(1)
    neg = zs[:, N_POS:N_POS + N_NEG].sum(1)
    neu = zs[:, N_POS + N_NEG:].sum(1)
    polar = pos + neg
    val = np.where(polar > 0, (pos - neg) / np.maximum(polar, 1e-9), 0.0)
    conf = np.clip(np.abs(val) * polar + 0.5 * neu, 0, 1)
    return val, conf


def build_features(kind, txt, img, zs, cos, sv, sc, rp=None, re_=None):
    """All arguments are batched arrays (first axis = tweets).
    rp / re_ are the tweet-RoBERTa class probabilities and embedding; when
    omitted the original SST-2 + CLIP feature set is returned."""
    txt, img, zs = np.atleast_2d(txt), np.atleast_2d(img), np.atleast_2d(zs)
    cos, sv, sc = (np.atleast_1d(a) for a in (cos, sv, sc))
    img_val, img_conf = image_scalars(zs)
    extra = np.empty((len(txt), 0)) if rp is None else np.c_[np.atleast_2d(rp), np.atleast_2d(re_)]
    if kind == "text":
        return np.c_[txt, sv, sc, extra]
    if kind == "image":
        return np.c_[img, img_val, img_conf, zs]
    scalars = np.c_[sv, sc, img_val, img_conf, zs, cos]
    return np.c_[txt, img, txt * img, np.abs(txt - img), scalars, extra]


_heads = None


def load_heads():
    """Returns the saved heads dict, or None if no model has been trained."""
    global _heads
    if _heads is None and os.path.exists(MODEL_PATH):
        import joblib
        _heads = joblib.load(MODEL_PATH)
    return _heads


def predict(heads, kind, txt, img, zs, cos, sv, sc, rp=None, re_=None):
    """Class probabilities (negative, neutral, positive) for one post."""
    X = build_features(kind, txt, img, zs, cos, sv, sc, rp, re_)
    return heads[kind].predict_proba(X)[0]
