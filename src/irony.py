"""
Irony / sarcasm detector: a RoBERTa model fine-tuned on the TweetEval irony
task (SemEval-2018). Returns the probability that a text is ironic.
"""

from functools import lru_cache

import numpy as np

from tweet_text import preprocess

MODEL_NAME = "cardiffnlp/twitter-roberta-base-irony"
THRESHOLD = 0.40  # picked on the TweetEval irony validation split (max F1)


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()
    return tok, model


def irony_probs(texts, batch_size=32):
    """Probability of irony for each text (numpy array)."""
    import torch
    tok, model = _load()
    out = []
    for s in range(0, len(texts), batch_size):
        batch = tok([preprocess(t) for t in texts[s:s + batch_size]], return_tensors="pt",
                    padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            out.append(model(**batch).logits.softmax(-1)[:, 1].numpy())
    return np.concatenate(out) if out else np.array([])


def irony_prob(text: str) -> float:
    return float(irony_probs([text])[0])
