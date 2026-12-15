"""
Image sentiment module, built on OpenAI's CLIP (vision-language model).

Two capabilities, both using the same CLIP model:

1. analyze_image(path)
   Zero-shot sentiment classification: CLIP scores the image against a set
   of valence-describing prompts ("a very happy/positive photo", "a very
   sad/negative photo", "a neutral, emotionally plain photo") and converts
   the softmax distribution into a valence + confidence, exactly like the
   text module's output shape.

2. clip_alignment_score(text, image_path)
   The "CLIPScore" trick: cosine similarity between the image embedding and
   the caption's embedding. A LOW score means the caption and the image are
   talking about different things / contradicting each other -- the
   fusion layer uses this as its primary signal for detecting incongruence
   (e.g. sarcasm: upbeat caption + visually negative image).
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
from PIL import Image, ImageOps

try:  # HEIC / HEIF / AVIF (phone photos, modern web images)
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass
from transformers import CLIPModel, CLIPProcessor

from text_model import ModalityResult

_MODEL_NAME = "openai/clip-vit-base-patch32"

_POSITIVE_PROMPTS = [
    "a happy smiling face in a bright sunny cheerful scene",
    "a joyful, celebratory, positive image",
    "a colorful pleasant scene that makes people feel good",
]
_NEGATIVE_PROMPTS = [
    "a sad frowning face in a dark gloomy stormy scene",
    "an angry, upsetting, negative image",
    "a bleak depressing scene that makes people feel bad",
]
_NEUTRAL_PROMPTS = [
    "a plain neutral image",
]
_ALL_PROMPTS = _POSITIVE_PROMPTS + _NEGATIVE_PROMPTS + _NEUTRAL_PROMPTS


def load_image(path: str) -> Image.Image:
    """Open any image format Pillow can read and return a clean RGB image:
    first frame of animations, EXIF rotation applied, transparency flattened
    onto white, 16-bit and palette modes converted."""
    try:
        img = Image.open(path)
        img.load()
    except Exception as e:
        raise ValueError("Could not read this file as an image (corrupt or unsupported format).") from e
    try:
        img.seek(0)
    except Exception:
        pass
    img = ImageOps.exif_transpose(img) or img
    if img.mode.startswith("I") or img.mode == "F":
        img = img.point(lambda v: v * (1 / 256)).convert("L")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.split()[3])
        return flat
    return img.convert("RGB")


@lru_cache(maxsize=1)
def _get_clip():
    model = CLIPModel.from_pretrained(_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(_MODEL_NAME)
    model.eval()
    return model, processor


def analyze_image(image_path: str) -> ModalityResult:
    """Zero-shot sentiment classification of an image via CLIP."""
    model, processor = _get_clip()
    image = load_image(image_path)

    inputs = processor(text=_ALL_PROMPTS, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0]  # (num_prompts,)

    n_pos, n_neg = len(_POSITIVE_PROMPTS), len(_NEGATIVE_PROMPTS)
    pos_score = probs[:n_pos].sum().item()
    neg_score = probs[n_pos:n_pos + n_neg].sum().item()
    neu_score = probs[n_pos + n_neg:].sum().item()

    polar = pos_score + neg_score
    valence = (pos_score - neg_score) / polar if polar > 0 else 0.0
    confidence = abs(valence) * polar + 0.5 * neu_score
    confidence = max(0.0, min(1.0, confidence))
    label = "POSITIVE" if valence > 0.15 else "NEGATIVE" if valence < -0.15 else "NEUTRAL"

    return ModalityResult(
        modality="image",
        valence=valence,
        confidence=confidence,
        raw_label=label,
        details={
            "image_path": image_path,
            "pos_score": pos_score,
            "neg_score": neg_score,
            "neu_score": neu_score,
        },
    )


def clip_alignment_score(text: str, image_path: str) -> float:
    """
    Cosine similarity between CLIP's text embedding of `text` and image
    embedding of `image_path`. Returns a value roughly in [-1, 1]; in
    practice CLIP similarities for *related* text/image pairs cluster
    around 0.2-0.35, and unrelated/contradictory pairs sit lower.
    We min-max rescale against a typical CLIP range so the fusion layer
    gets an intuitive [0, 1] "how well do these agree" score.
    """
    if not text or not text.strip():
        return 1.0  # no caption -> nothing to be incongruent with

    model, processor = _get_clip()
    image = load_image(image_path)

    inputs = processor(text=[text[:300]], images=image, return_tensors="pt",
                       padding=True, truncation=True, max_length=77)
    with torch.no_grad():
        outputs = model(**inputs)
        text_emb = outputs.text_embeds
        image_emb = outputs.image_embeds
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
        cos_sim = (text_emb @ image_emb.T).item()

    # Empirically CLIP cosine similarities for real caption/image pairs
    # fall roughly in [0.15, 0.40]. Rescale that window to [0, 1].
    rescaled = (cos_sim - 0.10) / (0.40 - 0.10)
    return max(0.0, min(1.0, rescaled))


def image_embeddings(images):
    """Unit-length CLIP embeddings for a list of PIL images (the same vectors
    as `image_embeds` from a full forward pass)."""
    model, processor = _get_clip()
    with torch.no_grad():
        pixels = processor(images=images, return_tensors="pt")["pixel_values"]
        e = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
    return e / e.norm(dim=-1, keepdim=True)


def text_embeddings(texts):
    """Unit-length CLIP embeddings for a list of strings."""
    model, processor = _get_clip()
    with torch.no_grad():
        tok = processor(text=texts, return_tensors="pt", padding=True)
        e = model.text_projection(model.text_model(**tok).pooler_output)
    return e / e.norm(dim=-1, keepdim=True)


@lru_cache(maxsize=1)
def _prompt_embeddings():
    model, processor = _get_clip()
    dummy = Image.new("RGB", (224, 224))
    with torch.no_grad():
        p = processor(text=_ALL_PROMPTS, images=dummy, return_tensors="pt", padding=True)
        emb = model(**p).text_embeds
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb, model.logit_scale.exp().item()


def clip_features(text, image_path):
    """One CLIP pass returning everything the trained heads need. Either input
    may be None; the unused embedding is then meaningless and must be ignored.
    Mirrors extract_features.py exactly so inference matches training."""
    import numpy as np
    model, processor = _get_clip()
    prompt_emb, scale = _prompt_embeddings()
    image = load_image(image_path) if image_path else Image.new("RGB", (224, 224))
    caption = text.strip() if text and text.strip() else "."
    inp = processor(text=[caption], images=image, return_tensors="pt", padding=True,
                    truncation=True, max_length=77)
    with torch.no_grad():
        out = model(**inp)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        zs = (scale * ie @ prompt_emb.T).softmax(dim=1)
        cos = (ie * te).sum(dim=1)
    return {
        "img_emb": ie[0].numpy().astype(np.float64),
        "txt_emb": te[0].numpy().astype(np.float64),
        "zs_probs": zs[0].numpy().astype(np.float64),
        "cos": float(cos.item()),
    }


def image_result_from_zs(zs_probs, image_path) -> ModalityResult:
    """ModalityResult built from zero-shot probabilities (same maths as analyze_image)."""
    from learned_fusion import image_scalars
    val, conf = image_scalars(zs_probs)
    val, conf = float(val[0]), float(conf[0])
    label = "POSITIVE" if val > 0.15 else "NEGATIVE" if val < -0.15 else "NEUTRAL"
    return ModalityResult("image", val, conf, label, {"image_path": image_path})


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "samples/sample_image.png"
    r = analyze_image(path)
    print(f"image sentiment: valence={r.valence:+.2f} conf={r.confidence:.2f} ({r.raw_label})")
    print(f"details: {r.details}")
    align = clip_alignment_score("a happy sunny day at the beach", path)
    print(f"alignment with 'a happy sunny day at the beach': {align:.2f}")
