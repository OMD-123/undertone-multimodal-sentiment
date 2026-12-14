"""
Text sentiment module.

Wraps a pretrained transformer (DistilBERT fine-tuned on SST-2) and exposes
a modality-agnostic output format: valence in [-1, 1] and a confidence in [0, 1].
Every modality module in this project returns this same shape so the fusion
layer can treat text / image / audio uniformly.
"""

from dataclasses import dataclass
from functools import lru_cache

from transformers import pipeline


@dataclass
class ModalityResult:
    modality: str
    valence: float       # -1 (very negative) .. +1 (very positive)
    confidence: float     # 0 .. 1, how sure the model is
    raw_label: str
    details: dict


@lru_cache(maxsize=1)
def _get_text_pipeline():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )


def analyze_text(text: str) -> ModalityResult:
    """Run sentiment analysis on raw text (caption, comment, tweet, etc.)."""
    if not text or not text.strip():
        return ModalityResult("text", 0.0, 0.0, "EMPTY", {"note": "no text provided"})

    clf = _get_text_pipeline()
    result = clf(text[:512])[0]  # model has a 512-token limit
    label = result["label"]
    score = result["score"]  # model's confidence in that label

    valence = score if label == "POSITIVE" else -score

    return ModalityResult(
        modality="text",
        valence=valence,
        confidence=score,
        raw_label=label,
        details={"input": text},
    )


if __name__ == "__main__":
    for sample in [
        "I absolutely love this product, best purchase ever!",
        "This is the worst service I've ever experienced.",
        "It's okay I guess, nothing special.",
    ]:
        r = analyze_text(sample)
        print(f"{sample!r:60} -> valence={r.valence:+.2f} conf={r.confidence:.2f} ({r.raw_label})")
