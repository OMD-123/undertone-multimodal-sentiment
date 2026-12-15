"""
Face expression reader.

The picture classifier was trained on tweet pictures (MVSA), where close-up
faces are rare, so it tended to read a calm, expressionless face as negative.
This reader was trained on labelled face photos (AffectNet, see train_face.py)
and works on CLIP image embeddings, so it adds no new network.

It is used only for close-ups:
  * OpenCV's face finder (Haar cascade) looks for a face. If the largest face
    covers enough of the picture, that face is cut out and read.
  * If no face is found (tight crops and drawings are often missed), a CLIP
    zero-shot check ("a close-up photo of a face" against other kinds of
    picture) decides whether the whole picture is a face.
Pictures with small faces (crowds, people in a scene) keep the normal reading.
"""

import os
import threading
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "..", "models", "face_head.joblib")

FACE_PROMPTS = [
    "a close-up photo of a person's face",
    "a portrait photo of a person looking at the camera",
    "a selfie of a person",
    "a drawing of a person's face",
]
OTHER_PROMPTS = [
    "a photo of a landscape",
    "a photo of food",
    "a photo of an animal",
    "a photo of a building or a street",
    "a screenshot with text",
    "a photo of a crowd of people far away",
    "a meme with text",
    "a photo of an object",
    "a poster or an advertisement",
]
MARGIN = 0.25  # extra space kept around a found face, as a share of its size


_local = threading.local()


def _cascade():
    """One face finder per thread. OpenCV's CascadeClassifier is not safe to
    share between threads: the web server and the Dask worker both call this
    from several threads at once, and a shared one crashed on about 5% of
    stream posts."""
    c = getattr(_local, "cascade", None)
    if c is None:
        import cv2
        c = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        _local.cascade = c
    return c


def find_face(img):
    """Largest face in a PIL image: (crop box with margin, share of the picture
    the face covers), or (None, 0.0) when no face is found."""
    w, h = img.size
    scale = 224 / min(w, h) if min(w, h) < 200 else 1.0
    gray = np.ascontiguousarray(img.convert("L").resize((int(w * scale), int(h * scale))), dtype=np.uint8)
    side = max(24, int(0.08 * min(gray.shape)))
    faces = _cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(side, side))
    if len(faces) == 0:
        return None, 0.0
    x, y, fw, fh = (v / scale for v in max(faces, key=lambda f: f[2] * f[3]))
    box = (max(0, x - MARGIN * fw), max(0, y - MARGIN * fh),
           min(w, x + fw * (1 + MARGIN)), min(h, y + fh * (1 + MARGIN)))
    return box, float(fw * fh / (w * h))


def face_check_scores(img_emb, text_emb, scale, n_face):
    """Share of CLIP's probability that goes to the face prompts (batched)."""
    logits = scale * np.atleast_2d(img_emb) @ text_emb.T
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[:, :n_face].sum(1)


def use_face_reader(found, face_size, check, threshold, min_face):
    """Which pictures get the face reading, and whether from the cut-out face."""
    found, face_size, check = np.asarray(found), np.asarray(face_size), np.asarray(check)
    close_up = found & (face_size >= min_face)
    return close_up | (~found & (check >= threshold)), close_up


@lru_cache(maxsize=1)
def _load():
    if not os.path.exists(MODEL_PATH):
        return None
    import joblib
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _prompt_matrix():
    from image_model import _get_clip, text_embeddings
    model, _ = _get_clip()
    saved = _load()
    t = text_embeddings(saved["face_prompts"] + saved["other_prompts"])
    return t.numpy().astype(np.float64), model.logit_scale.exp().item(), len(saved["face_prompts"])


def read_face(image, img_emb):
    """None when no face reader has been trained. Otherwise a dict: is_face,
    face_check (0-1), face_size (0-1), probs (negative, neutral, positive) or
    None, and the blend weight chosen in training."""
    saved = _load()
    if saved is None:
        return None
    from image_model import image_embeddings
    t, scale, n_face = _prompt_matrix()
    whole = np.asarray(img_emb, dtype=np.float64)
    check = float(face_check_scores(whole, t, scale, n_face)[0])
    box, size = find_face(image)
    use, close_up = use_face_reader([box is not None], [size], [check],
                                    saved["threshold"], saved["min_face"])
    out = {"is_face": bool(use[0]), "face_check": check, "face_size": size,
           "probs": None, "blend_weight": saved["blend_weight"]}
    if use[0]:
        emb = image_embeddings([image.crop(box)])[0].numpy() if close_up[0] else whole
        out["probs"] = saved["head"].predict_proba(np.asarray(emb, dtype=np.float64)[None, :])[0]
    return out
