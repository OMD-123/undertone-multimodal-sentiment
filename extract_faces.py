"""
CLIP image embeddings for labelled face photos, used to train the face
expression reader (train_face.py).

Data: AffectNet in YOLO format (Kaggle: fatihkgg/affectnet-yolo-format)

    kaggle datasets download -d fatihkgg/affectnet-yolo-format -p data/affectnet
    Expand-Archive data/affectnet/affectnet-yolo-format.zip data/affectnet
    python extract_faces.py      # -> data/face_features.npz and data/face_crops.npz

Second stage: the face finder (src/face_reader.py) is run on the AffectNet
validation/test photos and on every MVSA tweet picture, and each face it finds
is cut out and embedded, exactly as the app does at run time.

AffectNet's eight expressions are grouped into the project's three classes:
    POSITIVE  Happy
    NEUTRAL   Neutral
    NEGATIVE  Anger, Contempt, Disgust, Fear, Sad
Surprise is left out because it can be good or bad news.

The training split is sampled to a balanced set (the negative class takes the
same number from each of its five expressions); validation and test are kept
whole apart from Surprise.
"""

import argparse
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))

from face_reader import find_face  # noqa: E402
from image_model import _prompt_embeddings, image_embeddings, load_image  # noqa: E402
from learned_fusion import CLASS_NAMES  # noqa: E402

ROOT = os.path.join(HERE, "data", "affectnet", "YOLO_format")
OUT = os.path.join(HERE, "data", "face_features.npz")
OUT_CROPS = os.path.join(HERE, "data", "face_crops.npz")
MVSA = os.path.join(HERE, "data", "mvsa_features.npz")
MVSA_IMAGES = os.path.join(HERE, "data", "mvsa_single", "MVSA_Single", "data")
NAMES = ["Anger", "Contempt", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
TO_3 = {"Anger": 0, "Contempt": 0, "Disgust": 0, "Fear": 0, "Sad": 0, "Neutral": 1, "Happy": 2}


def listing(split):
    """(image path, AffectNet expression) for every labelled image in a split."""
    out = []
    lab_dir, img_dir = os.path.join(ROOT, split, "labels"), os.path.join(ROOT, split, "images")
    images = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}
    for f in sorted(os.listdir(lab_dir)):
        stem = os.path.splitext(f)[0]
        with open(os.path.join(lab_dir, f)) as fh:
            first = fh.readline().split()
        if first and stem in images:
            out.append((os.path.join(img_dir, images[stem]), NAMES[int(first[0])]))
    return out


def balanced(items, per_class, seed=0):
    rng = random.Random(seed)
    by_expr = {}
    for path, expr in items:
        by_expr.setdefault(expr, []).append((path, expr))
    picked = []
    for cls in range(3):
        exprs = [e for e, c in TO_3.items() if c == cls]
        share = per_class // len(exprs)
        for e in exprs:
            pool = by_expr.get(e, [])
            rng.shuffle(pool)
            picked += pool[:share]
    return picked


def embed(items, batch=32):
    prompt_emb, scale = _prompt_embeddings()
    embs, zs = [], []
    t0 = time.time()
    for i in range(0, len(items), batch):
        images = [load_image(p) for p, _ in items[i:i + batch]]
        e = image_embeddings(images)
        with torch.no_grad():
            zs.append((scale * e @ prompt_emb.T).softmax(dim=1).numpy())
        embs.append(e.numpy())
        done = min(i + batch, len(items))
        if done % 640 < batch or done == len(items):
            rate = done / (time.time() - t0)
            print(f"  {done}/{len(items)}  ({rate:.1f} img/s)", flush=True)
    return np.concatenate(embs).astype(np.float32), np.concatenate(zs).astype(np.float32)


def cut_out_faces(paths, batch=32):
    """Face finder on each picture; CLIP embedding of each face it cuts out."""
    sizes, found, crops, where = [], [], [], []
    for i, p in enumerate(paths):
        img = load_image(p)
        box, size = find_face(img)
        sizes.append(size)
        found.append(box is not None)
        if box is not None:
            crops.append(img.crop(box))
            where.append(i)
        if i % 1000 == 0:
            print(f"  face finder {i}/{len(paths)}", flush=True)
    emb = np.zeros((len(paths), 512), np.float32)
    for k in range(0, len(crops), batch):
        emb[where[k:k + batch]] = image_embeddings(crops[k:k + batch]).numpy()
    return np.array(sizes), np.array(found), emb


def crops_stage():
    d = np.load(OUT)
    keep = np.where(d["split"] != "train")[0]
    m = np.load(MVSA)
    print("cutting out faces: MVSA tweet pictures")
    mf, mfound, me = cut_out_faces([os.path.join(MVSA_IMAGES, f"{i}.jpg") for i in m["ids"]])
    print("cutting out faces: AffectNet validation and test")
    af, afound, ae = cut_out_faces([os.path.join(HERE, p) for p in d["path"][keep]])
    np.savez(OUT_CROPS, mvsa_frac=mf, mvsa_found=mfound, mvsa_crop=me,
             aff_frac=af, aff_found=afound, aff_crop=ae, aff_index=keep)
    print("saved", OUT_CROPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-class", type=int, default=2500)
    ap.add_argument("--crops-only", action="store_true", help="skip stage 1 (face_features.npz exists)")
    args = ap.parse_args()
    if args.crops_only:
        crops_stage()
        return

    splits = {
        "train": balanced([x for x in listing("train") if x[1] in TO_3], args.train_per_class),
        "valid": [x for x in listing("valid") if x[1] in TO_3],
        "test": [x for x in listing("test") if x[1] in TO_3],
    }
    paths, exprs, split_of = [], [], []
    for name, items in splits.items():
        counts = {c: sum(TO_3[e] == i for _, e in items) for i, c in enumerate(CLASS_NAMES)}
        print(f"{name}: {len(items)} images {counts}")
        paths += [p for p, _ in items]
        exprs += [e for _, e in items]
        split_of += [name] * len(items)

    emb, zs = embed(list(zip(paths, exprs)))
    np.savez_compressed(
        OUT, img_emb=emb, zs_probs=zs,
        label=np.array([TO_3[e] for e in exprs], dtype=np.int64),
        expression=np.array(exprs), split=np.array(split_of),
        path=np.array([os.path.relpath(p, HERE) for p in paths]))
    print("saved", OUT)
    crops_stage()


if __name__ == "__main__":
    main()
