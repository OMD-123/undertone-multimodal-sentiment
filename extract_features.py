"""
One-time feature extraction over MVSA-Single with all encoders frozen.

Saves data/mvsa_features.npz containing, per tweet:
  ids, text_label, image_label        labels (0=negative, 1=neutral, 2=positive)
  img_emb, txt_emb                    CLIP embeddings (L2-normalised, 512-d each)
  zs_probs                            CLIP zero-shot probabilities over the 7 sentiment prompts
  sst_valence, sst_conf               DistilBERT SST-2 caption sentiment
  cos                                 raw CLIP caption/image cosine similarity
"""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import CLIPModel, CLIPProcessor, pipeline  # noqa: E402

import image_model as im  # noqa: E402

ROOT = os.path.join(HERE, "data", "mvsa_single", "MVSA_Single")
OUT = os.path.join(HERE, "data", "mvsa_features.npz")
LAB = {"negative": 0, "neutral": 1, "positive": 2}
BATCH = 32


def read_labels():
    rows = []
    with open(os.path.join(ROOT, "labelResultAll.txt"), encoding="utf-8") as f:
        next(f)
        for line in f:
            i, lab = line.strip().split("\t")
            t, g = lab.split(",")
            rows.append((int(i), LAB[t], LAB[g]))
    return rows


def read_text(i):
    with open(os.path.join(ROOT, "data", f"{i}.txt"), encoding="utf-8", errors="ignore") as f:
        return f.read().strip() or "."


def main():
    rows = read_labels()
    model = CLIPModel.from_pretrained(im._MODEL_NAME).eval()
    proc = CLIPProcessor.from_pretrained(im._MODEL_NAME)
    sst = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

    dummy = Image.new("RGB", (224, 224))
    with torch.no_grad():
        p = proc(text=im._ALL_PROMPTS, images=dummy, return_tensors="pt", padding=True)
        prompt_emb = model(**p).text_embeds
        prompt_emb = prompt_emb / prompt_emb.norm(dim=-1, keepdim=True)
        scale = model.logit_scale.exp().item()

    keep, data = [], {k: [] for k in ["img", "txt", "zs", "cos", "sv", "sc"]}
    t0 = time.time()
    for s in range(0, len(rows), BATCH):
        chunk = rows[s:s + BATCH]
        imgs, caps, ok = [], [], []
        for (i, tl, il) in chunk:
            try:
                imgs.append(Image.open(os.path.join(ROOT, "data", f"{i}.jpg")).convert("RGB"))
                caps.append(read_text(i))
                ok.append((i, tl, il))
            except Exception:
                continue
        if not ok:
            continue
        with torch.no_grad():
            inp = proc(text=caps, images=imgs, return_tensors="pt", padding=True,
                       truncation=True, max_length=77)
            out = model(**inp)
            ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
            zs = (scale * ie @ prompt_emb.T).softmax(dim=1)
            cos = (ie * te).sum(dim=1)
        res = sst(caps, truncation=True, max_length=128, batch_size=BATCH)
        for r in res:
            data["sv"].append(r["score"] if r["label"] == "POSITIVE" else -r["score"])
            data["sc"].append(r["score"])
        data["img"].append(ie.numpy())
        data["txt"].append(te.numpy())
        data["zs"].append(zs.numpy())
        data["cos"].append(cos.numpy())
        keep.extend(ok)
        if (s // BATCH) % 10 == 0:
            done = s + len(chunk)
            print(f"{done}/{len(rows)}  {done / (time.time() - t0):.1f} tweets/s", flush=True)

    keep = np.array(keep)
    np.savez_compressed(
        OUT,
        ids=keep[:, 0], text_label=keep[:, 1], image_label=keep[:, 2],
        img_emb=np.concatenate(data["img"]), txt_emb=np.concatenate(data["txt"]),
        zs_probs=np.concatenate(data["zs"]), cos=np.concatenate(data["cos"]),
        sst_valence=np.array(data["sv"]), sst_conf=np.array(data["sc"]),
    )
    print(f"saved {len(keep)} tweets to {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
