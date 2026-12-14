"""
Incongruence-aware, confidence-weighted multimodal fusion.

Most multimodal sentiment systems average or concatenate modality outputs and
silently lose information when the modalities disagree. This layer does three
extra things:

1. Confidence weighting
   Each modality's weight is proportional to (prior * confidence^GAMMA), so a
   modality that is unsure, empty or missing contributes little. Missing
   modalities simply drop out; the pipeline works with any subset of
   text / image / audio.

2. Incongruence detection
   Two signals are combined into one score in [0, 1]:
     - valence disagreement: weighted spread of the modality valences
     - semantic misalignment: 1 - CLIPScore between the caption and the image
   High incongruence means the post says one thing and shows or sounds like
   another, which is the signature of sarcasm, irony and misleading captions.

3. Incongruence-aware re-weighting
   When the words (written text and transcribed speech) are positive but the
   image is negative and incongruence is high, the post is flagged as likely
   sarcasm and the verbal weights are discounted, because words are the easiest
   channel to say one thing in. The final valence then follows the visual
   evidence.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from text_model import ModalityResult

PRIOR = {"text": 1.0, "image": 0.8, "audio": 0.9}
GAMMA = 2.0
SARCASM_THRESHOLD = 0.45
VERBAL_DISCOUNT = 0.75
POLARITY_BAND = 0.25


@dataclass
class FusedResult:
    label: str
    valence: float
    confidence: float
    incongruence: float
    sarcasm_likely: bool
    weights: dict
    modalities: dict
    arousal: Optional[float] = None
    alignment: Optional[float] = None
    notes: list = field(default_factory=list)

    def to_dict(self):
        return {
            "label": self.label,
            "valence": round(self.valence, 3),
            "confidence": round(self.confidence, 3),
            "incongruence": round(self.incongruence, 3),
            "sarcasm_likely": self.sarcasm_likely,
            "arousal": None if self.arousal is None else round(self.arousal, 3),
            "text_image_alignment": None if self.alignment is None else round(self.alignment, 3),
            "weights": {k: round(v, 3) for k, v in self.weights.items()},
            "modalities": self.modalities,
            "notes": self.notes,
        }


def _normalise(weights: dict) -> dict:
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()} if total > 0 else weights


def _label(valence: float) -> str:
    if valence > POLARITY_BAND:
        return "POSITIVE"
    if valence < -POLARITY_BAND:
        return "NEGATIVE"
    return "NEUTRAL"


def fuse(results: list, alignment: Optional[float] = None) -> FusedResult:
    """
    results:   ModalityResult objects for whichever modalities were provided
    alignment: CLIPScore text<->image agreement in [0, 1], if both were provided
    """
    by_mod = {r.modality: r for r in results}
    active = {m: r for m, r in by_mod.items() if r.confidence > 0}
    summary = {
        m: {
            "valence": round(r.valence, 3),
            "confidence": round(r.confidence, 3),
            "label": r.raw_label,
        }
        for m, r in by_mod.items()
    }
    arousal = by_mod["audio"].details.get("arousal") if "audio" in by_mod else None

    if not active:
        return FusedResult("NO_SIGNAL", 0.0, 0.0, 0.0, False, {}, summary,
                           arousal, alignment, ["no modality produced a usable signal"])

    notes = []

    # 1. confidence-weighted attention
    weights = _normalise({m: PRIOR[m] * (r.confidence ** GAMMA) for m, r in active.items()})
    valences = {m: r.valence for m, r in active.items()}

    # 2. incongruence
    parts, part_w = [], []
    if len(active) > 1:
        mean_v = sum(weights[m] * valences[m] for m in active)
        spread = np.sqrt(sum(weights[m] * (valences[m] - mean_v) ** 2 for m in active))
        parts.append(min(1.0, float(spread)))
        part_w.append(0.65)
    if alignment is not None:
        parts.append(1.0 - alignment)
        part_w.append(0.35)
    incongruence = float(np.average(parts, weights=part_w)) if parts else 0.0

    # 3. incongruence-aware re-weighting
    sarcasm = False
    verbal = [m for m in ("text", "audio") if m in active]
    if verbal and "image" in active:
        verbal_w = sum(weights[m] for m in verbal)
        verbal_v = sum(weights[m] * valences[m] for m in verbal) / verbal_w
        if (
            verbal_v > POLARITY_BAND
            and valences["image"] < -POLARITY_BAND
            and incongruence >= SARCASM_THRESHOLD
        ):
            sarcasm = True
            for m in verbal:
                weights[m] *= (1 - VERBAL_DISCOUNT)
            weights = _normalise(weights)
            notes.append(
                "Positive wording conflicts with a negative image; verbal weights "
                f"discounted by {int(VERBAL_DISCOUNT * 100)}% (likely sarcasm or irony)."
            )

    fused_v = float(sum(weights[m] * valences[m] for m in active))
    fused_c = float(sum(weights[m] * active[m].confidence for m in active))
    fused_c *= 1 - 0.5 * incongruence

    label = _label(fused_v)
    if incongruence >= SARCASM_THRESHOLD and not sarcasm:
        label = "MIXED"
        notes.append("Modalities disagree without a clear sarcasm pattern; labelled MIXED.")

    return FusedResult(label, fused_v, fused_c, incongruence, sarcasm, weights,
                       summary, arousal, alignment, notes)
