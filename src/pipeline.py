"""
End-to-end pipeline: one social media post in, one fused sentiment record out.

A post may contain any subset of {text, image_path, audio_path}.

Fusion modes
  learned  Trained heads (trained on MVSA, see train.py) decide the label from
           the post's words (caption plus transcribed speech) and the image.
           Used automatically when models/fusion_heads.joblib exists.
  rules    The hand-set confidence-weighted fusion in fusion.py. Used when no
           trained model exists, or on request.

In both modes the rule-based incongruence score and sarcasm flag are reported
as experimental diagnostics; they do not change the trained label.
"""

import difflib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from audio_model import analyze_audio
from explain import explain
from fusion import fuse
from face_reader import read_face
from image_model import clip_features, image_result_from_zs, load_image
from learned_fusion import CLASS_NAMES, load_heads, predict
from text_model import ModalityResult, analyze_text


LABELS4 = CLASS_NAMES + ["MIXED"]
DEEP_TEXT_DEFAULT = os.environ.get("SENTIMENT_DEEP_TEXT", "1") != "0"


MIXED_MIN = 0.80   # judge must be this sure the text is mixed (it over-calls mixed on ordinary tweets)
IRONY_FLIP_MIN = 0.90  # irony detector must be this sure before a positive reading is reversed


def _read_intent(eff_text, probs):
    """Second opinion on the words: a few-shot LLM judge (reads for intent, can say
    MIXED) averaged with the trained classifier, then the irony detector reverses a
    positive reading of ironic text. Returns (4-class probs, label, irony prob,
    irony reversed?, notes)."""
    from irony import irony_prob
    from llm_judge import judge_probs
    judge = judge_probs(eff_text)
    irony = irony_prob(eff_text)
    p4 = 0.5 * np.append(probs, 0.0) + 0.5 * judge
    notes, reversed_ = [], False
    if int(judge.argmax()) == 3 and judge[3] >= MIXED_MIN:
        return p4, "MIXED", irony, False, ["The text expresses both positive and negative opinions (judge reader)."]
    if irony >= IRONY_FLIP_MIN and p4[2] > p4[0]:
        p4[0], p4[2] = p4[2], p4[0]
        reversed_ = True
        notes.append(f"Irony detector flagged the text ({irony:.2f}); its positive reading was reversed.")
    return p4, LABELS4[int(p4.argmax())], irony, reversed_, notes


VOICE_WEIGHT = 0.15   # voice tone transfers weakly across recording setups (see results/voice_metrics.json), so it only nudges the decision
TONE_CONFLICT = 0.4   # words and tone each this far from neutral, in opposite directions


def _valence(p, label):
    """Positive minus negative probability, kept inside the zone of the label.
    The page and the explanation call a score above +0.25 positive and below
    -0.25 negative, so without this a NEUTRAL post leaning negative (say
    negative 0.47, neutral 0.48) would show its marker and reader chip as
    negative. The lean stays visible inside the neutral zone."""
    v = float(p[2] - p[0])
    if label == "NEUTRAL":
        return float(np.clip(v, -0.2, 0.2))
    if label == "POSITIVE":
        return max(v, 0.3)
    if label == "NEGATIVE":
        return min(v, -0.3)
    return v  # MIXED


def _apply_voice(fused, voice):
    """Late-fuse the voice-tone probabilities (neg/neu/pos) into the decision and flag
    disagreement between what is said and how it sounds."""
    vp = np.asarray(voice, dtype=float)
    v_val = float(vp[2] - vp[0])
    fused["voice"] = {"probs": {n: round(float(x), 3) for n, x in zip(("negative", "neutral", "positive"), vp)},
                      "label": ("NEGATIVE", "NEUTRAL", "POSITIVE")[int(vp.argmax())], "tone_conflict": False}
    notes = fused.setdefault("notes", [])
    if fused.get("fusion") != "learned":
        return
    keys = ("negative", "neutral", "positive")
    p3 = np.array([fused["learned_probs"][k] for k in keys], dtype=float)
    mixed = float(fused["learned_probs"].get("mixed", 0.0))
    p3n = p3 / max(p3.sum(), 1e-9)
    words_val = float(p3n[2] - p3n[0])
    if (words_val > TONE_CONFLICT and v_val < -TONE_CONFLICT) or (words_val < -TONE_CONFLICT and v_val > TONE_CONFLICT):
        fused["voice"]["tone_conflict"] = True
        notes.append("The words and the tone of voice disagree (" +
                     ("positive words, negative tone" if words_val > 0 else "negative words, positive tone") + ").")
    if fused["label"] == "MIXED":
        return
    c = p3n ** (1 - VOICE_WEIGHT) * np.clip(vp, 1e-4, 1) ** VOICE_WEIGHT
    c = c / c.sum()
    fused["label"] = ("NEGATIVE", "NEUTRAL", "POSITIVE")[int(c.argmax())]
    fused["valence"] = round(_valence(c, fused["label"]), 3)
    fused["confidence"] = round(float(c.max()), 3)
    out = np.append(c * (1 - mixed), mixed)
    fused["learned_probs"] = {n: round(float(x), 3) for n, x in zip(keys + ("mixed",), out)}
    notes.append("Voice tone was combined with the words and image (weight "
                 f"{VOICE_WEIGHT:.2f}).")


def _tweet_readings(fused, caption, transcript):
    """Show the tweet-trained 3-class reader (it knows 'neutral') in the per-reader table
    for the caption and the spoken words. Display only: the label is decided elsewhere."""
    from tweet_text import tweet_features
    for key, t in (("text", caption), ("audio", transcript)):
        if t and key in fused["modalities"]:
            p, _ = tweet_features(t)
            label = ("NEGATIVE", "NEUTRAL", "POSITIVE")[int(p.argmax())]
            fused["modalities"][key].update({
                "valence": round(_valence(p, label), 3), "confidence": round(float(p.max()), 3),
                "label": label})


def _picture_reading(heads, clip, image_path):
    """The picture's own reading: the trained picture classifier, blended with
    the face expression reader when the picture is mainly a face (see
    train_face.py). Without trained models it falls back to CLIP zero-shot.
    Returns (ModalityResult, class probabilities or None, note or None)."""
    if heads is None:
        return image_result_from_zs(clip["zs_probs"], image_path), None, None
    probs = predict(heads, "image", clip["txt_emb"], clip["img_emb"], clip["zs_probs"],
                    clip["cos"], 0.0, 0.0)
    face = read_face(load_image(image_path), clip["img_emb"])
    note = None
    if face is not None and face["is_face"]:
        w = face["blend_weight"]
        probs = w * face["probs"] + (1 - w) * probs
        note = ("The picture is mainly a face, so the face expression reader "
                "(trained on AffectNet) was used for the picture.")
    details = {"image_path": image_path,
               "face_check": None if face is None else round(face["face_check"], 3),
               "face_size": None if face is None else round(face["face_size"], 3)}
    label = CLASS_NAMES[int(probs.argmax())]
    res = ModalityResult("image", _valence(probs, label), float(probs.max()), label, details)
    return res, probs, note


def _alignment(cos: float) -> float:
    return float(max(0.0, min(1.0, (cos - 0.10) / 0.30)))


def analyze_post(text=None, image_path=None, audio_path=None, use_llm=True,
                 post_id=None, fusion="auto", deep_text=None) -> dict:
    deep_text = DEEP_TEXT_DEFAULT if deep_text is None else deep_text
    t0 = time.time()
    heads = load_heads() if fusion in ("auto", "learned") else None
    if fusion == "learned" and heads is None:
        raise RuntimeError("No trained model found. Run extract_features.py, "
                           "extract_roberta.py and train_final.py first.")

    caption = (text or "").strip()
    has_text = bool(caption)
    results, post, errors = [], {}, {}
    ms = {k: 0.0 for k in ("transcribe", "words", "image", "tone", "intent", "decide", "explain")}
    clock = time.perf_counter
    t = clock()
    text_res = analyze_text(caption) if has_text else None
    ms["words"] += clock() - t
    if text_res:
        results.append(text_res)

    audio_res = None
    if audio_path:
        try:
            t = clock()
            audio_res = analyze_audio(audio_path)
            total = clock() - t
            tone_s = audio_res.details.get("ms_tone", 0) / 1000
            ms["tone"] += tone_s
            ms["transcribe"] += max(0.0, total - tone_s)
            results.append(audio_res)
            post["audio_transcript"] = audio_res.details.get("transcript")
        except Exception as e:
            errors["audio"] = str(e)

    # The trained classifier reads the post's words: the caption plus whatever
    # was said in the audio (skipped when the speech just repeats the caption).
    transcript = (post.get("audio_transcript") or "").strip()
    eff_text = caption
    if transcript and difflib.SequenceMatcher(None, caption.lower(), transcript.lower()).ratio() < 0.8:
        eff_text = f"{caption} {transcript}".strip()
    has_eff = bool(eff_text)
    t = clock()
    eff_res = text_res if eff_text == caption else (analyze_text(eff_text) if has_eff else None)
    ms["words"] += clock() - t

    clip, alignment, picture_probs, face_note = None, None, None, None
    t = clock()
    if image_path or (heads is not None and has_eff):
        try:
            clip = clip_features(eff_text if has_eff else None, image_path)
        except Exception as e:
            errors["image"] = str(e)
            image_path = None
            if heads is not None and has_eff:
                clip = clip_features(eff_text, None)
    if clip is not None and image_path:
        picture, picture_probs, face_note = _picture_reading(heads, clip, image_path)
        results.append(picture)
        if has_text:
            alignment = _alignment(clip["cos"])
    ms["image" if image_path else "words"] += clock() - t

    t = clock()
    fused = fuse(results, alignment).to_dict()
    fused["fusion"] = "rules"
    ms["decide"] += clock() - t
    t = clock()
    _tweet_readings(fused, caption if has_text else None,
                    transcript if audio_res is not None and audio_res.confidence > 0 else None)
    ms["words"] += clock() - t

    visual_ok = bool(image_path) and clip is not None
    if heads is not None and (has_eff or visual_ok) and clip is not None:
        kind = "both" if (has_eff and visual_ok) else "text" if has_eff else "image"
        rp = re_ = None
        t = clock()
        if heads.get("v2") and has_eff:
            from tweet_text import tweet_features
            rp, re_ = tweet_features(eff_text)
        ms["words"] += clock() - t
        t = clock()
        sv = eff_res.valence if eff_res else 0.0
        sc = eff_res.confidence if eff_res else 0.0
        if kind == "image" and picture_probs is not None:
            probs = picture_probs  # picture only: same reading as the picture reader
        else:
            probs = predict(heads, kind, clip["txt_emb"], clip["img_emb"], clip["zs_probs"],
                            clip["cos"], sv, sc, rp, re_)
        p4, label = np.append(probs, 0.0), CLASS_NAMES[int(probs.argmax())]
        ms["decide"] += clock() - t
        irony = None
        reader_notes, reversed_ = [], False
        if deep_text and has_eff:
            t = clock()
            p4, label, irony, reversed_, reader_notes = _read_intent(eff_text, probs)
            ms["intent"] += clock() - t
        notes = [f"Label from the trained {kind} classifier (MVSA)"
                 + (" combined with an intent reader (LLM judge and irony detector)." if irony is not None else ".")
                 + " Incongruence and the image/text sarcasm cue are experimental diagnostics."]
        notes += reader_notes
        if face_note:
            notes.append(face_note)
        if eff_text != caption:
            notes.append("Speech was transcribed and read as part of the post text.")
        confidence = float(p4[3]) if label == "MIXED" else float(p4.max())
        fused.update({
            "fusion": "learned",
            "rule_based_label": fused["label"],
            "label": label,
            "valence": round(_valence(p4, label), 3),
            "confidence": round(confidence, 3),
            "weights": {"trained_head": 1.0},
            "learned_probs": {n.lower(): round(float(p), 3) for n, p in zip(LABELS4, p4)},
            "irony_probability": None if irony is None else round(float(irony), 3),
            "irony_reversed": reversed_,
            "notes": notes,
        })
        if reversed_:
            fused["sarcasm_likely"] = True

    # voice tone only when real speech was found: the tone model was trained on human speech
    voice = audio_res.details.get("voice_probs") if audio_res is not None and audio_res.confidence > 0 else None
    if voice is not None:
        t = clock()
        _apply_voice(fused, voice)
        ms["decide"] += clock() - t

    out = {"id": post_id, **fused}
    t = clock()
    out["explanation"] = explain(fused, post, use_llm=use_llm)
    ms["explain"] += clock() - t
    speech = audio_res is not None and audio_res.confidence > 0
    ran = {"transcribe": audio_res is not None, "words": has_eff, "image": bool(image_path) and clip is not None,
           "tone": voice is not None, "intent": fused.get("irony_probability") is not None, "decide": True, "explain": True}
    names = {"transcribe": "transcribe-speech", "words": "read-words", "image": "read-image", "tone": "listen-to-tone",
             "intent": "check-intent", "decide": "decide", "explain": "explain"}
    out["trace"] = [{"step": names[k], "status": "completed" if ran[k] else "skipped",
                     "ms": int(ms[k] * 1000) if ran[k] else 0} for k in names]
    if audio_res is not None and not speech:
        out["trace"][3]["note"] = "no speech found"
    if post.get("audio_transcript"):
        out["audio_transcript"] = post["audio_transcript"]
    if errors:
        out["errors"] = errors
    out["latency_s"] = round(time.time() - t0, 2)
    return out


def analyze_batch(posts, use_llm=False, fusion="auto"):
    """Process an iterable of post dicts. Yields one result dict per post.
    Each post: {"id", "text", "image_path", "audio_path"}."""
    for p in posts:
        yield analyze_post(p.get("text"), p.get("image_path"), p.get("audio_path"),
                           use_llm=use_llm, post_id=p.get("id"), fusion=fusion)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Analyze one post")
    ap.add_argument("--text")
    ap.add_argument("--image")
    ap.add_argument("--audio")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--fusion", default="auto", choices=["auto", "learned", "rules"])
    a = ap.parse_args()
    print(json.dumps(analyze_post(a.text, a.image, a.audio, use_llm=not a.no_llm,
                                  fusion=a.fusion), indent=2))
