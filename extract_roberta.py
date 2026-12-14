"""
Adds tweet-specific text features for the MVSA tweets, in the same row order as
data/mvsa_features.npz. Uses a RoBERTa model pretrained on tweets with a
3-class (negative / neutral / positive) head. Saves data/mvsa_roberta.npz with:
  probs   (n, 3)    class probabilities
  emb     (n, 768)  final-layer first-token embedding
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from tweet_text import MODEL_NAME, preprocess  # noqa: E402

ROOT = os.path.join(HERE, "data", "mvsa_single", "MVSA_Single", "data")
BATCH = 32


def main():
    ids = np.load(os.path.join(HERE, "data", "mvsa_features.npz"))["ids"]
    texts = []
    for i in ids:
        with open(os.path.join(ROOT, f"{i}.txt"), encoding="utf-8", errors="ignore") as f:
            texts.append(preprocess(f.read()))

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()
    print("label order:", model.config.id2label, flush=True)

    probs, embs, t0 = [], [], time.time()
    for s in range(0, len(texts), BATCH):
        batch = tok(texts[s:s + BATCH], return_tensors="pt", padding=True,
                    truncation=True, max_length=128)
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True)
        probs.append(out.logits.softmax(-1).numpy())
        embs.append(out.hidden_states[-1][:, 0].numpy())
        if (s // BATCH) % 20 == 0:
            print(f"{s + len(batch['input_ids'])}/{len(texts)}  "
                  f"{(s + BATCH) / (time.time() - t0):.1f} tweets/s", flush=True)

    np.savez_compressed(os.path.join(HERE, "data", "mvsa_roberta.npz"),
                        probs=np.concatenate(probs), emb=np.concatenate(embs))
    print(f"saved in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
