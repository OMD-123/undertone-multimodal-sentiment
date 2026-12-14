"""
Tweet-specific text sentiment: a RoBERTa model pretrained on tweets with a
3-class head (negative / neutral / positive). Unlike SST-2 (movie reviews,
binary) it knows about neutral text and social media style.
"""

from functools import lru_cache

import numpy as np

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def preprocess(text: str) -> str:
    """Replace user mentions and links with placeholders, as the model expects."""
    out = []
    for t in text.strip().split(" "):
        t = "@user" if t.startswith("@") and len(t) > 1 else t
        t = "http" if t.startswith("http") else t
        out.append(t)
    return " ".join(out) or "."


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()
    return tok, model


def tweet_features(text: str):
    """Returns (probs[3] = neg/neu/pos, embedding[768])."""
    import torch
    tok, model = _load()
    batch = tok([preprocess(text)], return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True)
    return (out.logits.softmax(-1)[0].numpy().astype(np.float64),
            out.hidden_states[-1][0, 0].numpy().astype(np.float64))
