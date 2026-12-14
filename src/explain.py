"""
Explanation layer: turns the fused numbers into a short plain-language rationale.

A small instruction-tuned LLM (Qwen2.5-0.5B-Instruct, runs on CPU) is given
ONLY the structured facts produced by the perception and fusion stages and is
asked to explain them. It never sees the raw post and is not asked to judge
sentiment itself, so it cannot change the result; it only narrates it.

A deterministic template explanation is always produced as well. If the LLM is
unavailable, or its output looks off (empty, too short), the template is used.
"""

from functools import lru_cache

import os

_LLM_NAME = os.environ.get("SENTIMENT_LLM", "Qwen/Qwen2.5-1.5B-Instruct")


@lru_cache(maxsize=1)
def _get_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(_LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(_LLM_NAME)
    model.eval()
    return tok, model


def _tone(v: float) -> str:
    return "positive" if v > 0.25 else "negative" if v < -0.25 else "neutral"


def _level(x: float, low: float = 0.33, high: float = 0.66) -> str:
    return "low" if x < low else "high" if x >= high else "moderate"


def facts_for(fused: dict, post: dict) -> str:
    """Verbalised facts. Numbers are converted to words on purpose: small LLMs
    misread raw scores, but reliably repeat plain categories."""
    lines = []
    for m, info in fused["modalities"].items():
        if info["confidence"] > 0:
            lines.append(f"- The {m} is {_tone(info['valence'])}.")
        else:
            lines.append(f"- The {m} gave no usable signal.")
    if fused.get("text_image_alignment") is not None:
        a = _level(fused["text_image_alignment"])
        lines.append(f"- The caption and the image match {'poorly' if a == 'low' else 'well' if a == 'high' else 'partly'}.")
    if fused.get("arousal") is not None:
        lines.append(f"- The voice sounds {'calm' if _level(fused['arousal']) == 'low' else 'intense' if _level(fused['arousal']) == 'high' else 'moderately animated'}.")
    inc = _level(fused["incongruence"], 0.3, 0.45)
    lines.append(f"- Disagreement between the modalities is {inc}.")
    if fused.get("fusion") == "learned":
        lines.append("- The final label comes from a classifier trained on labelled tweets"
                     + (", checked by a second reader that looks at the writer's intent." if fused.get("irony_probability") is not None else "."))
        if fused.get("irony_reversed"):
            lines.append("- The text was detected as ironic, so its positive wording was reversed to negative.")
        if fused["label"] == "MIXED":
            lines.append("- The text contains both positive and negative opinions.")
        lines.append("- An experimental sarcasm check found a sign of sarcasm, but it does not change the label."
                     if fused["sarcasm_likely"] else "- An experimental sarcasm check found no sign of sarcasm.")
    else:
        lines.append("- Sarcasm was detected." if fused["sarcasm_likely"] else "- Sarcasm was not detected.")
    lines.append(f"- The final label is {fused['label']}.")
    return "\n".join(lines)


def _whole_sentences(text: str) -> str:
    """Drop a trailing fragment cut off by the token limit."""
    text = text.strip()
    if text and text[-1] in ".!?":
        return text
    cut = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    return text[: cut + 1].strip() if cut > 0 else text


def template_explanation(fused: dict) -> str:
    present = [m for m, i in fused["modalities"].items() if i["confidence"] > 0]
    if fused["label"] == "NO_SIGNAL":
        return "No modality produced a usable signal, so no sentiment could be determined."
    parts = []
    for m in present:
        i = fused["modalities"][m]
        parts.append(f"the {m} reads {_tone(i['valence'])}")
    text = "Overall " + fused["label"].lower() + ": " + ", ".join(parts) + "."
    if fused.get("fusion") == "learned":
        if fused["label"] == "MIXED":
            return "The text contains both positive and negative opinions, so it is labelled mixed. Individually, " + ", ".join(parts) + "."
        if fused.get("irony_reversed"):
            return ("The wording looks positive but the irony detector flagged it as ironic, so the sentiment was "
                    f"reversed to {fused['label'].lower()}. Individually, " + ", ".join(parts) + ".")
        text = (f"The trained classifier labelled this post {fused['label'].lower()} "
                f"(confidence {fused['confidence']:.2f}). Individually, " + ", ".join(parts) + ".")
        if fused["sarcasm_likely"]:
            text += (" The experimental sarcasm check found a clash between positive wording and a "
                     "negative image, but it is a diagnostic only and did not change the label.")
        return text
    if fused["sarcasm_likely"]:
        text += (" The positive wording clashes with the negative image or tone, which points to "
                 "sarcasm, so the wording was down-weighted in favour of the non-verbal evidence.")
    elif fused["label"] == "MIXED":
        text += " The modalities disagree strongly, so the result is reported as mixed."
    return text


def explain(fused: dict, post: dict, use_llm: bool = True) -> dict:
    template = template_explanation(fused)
    if not use_llm or fused["label"] == "NO_SIGNAL":
        return {"explanation": template, "source": "template"}

    try:
        import torch
        tok, model = _get_llm()
        messages = [
            {"role": "system",
             "content": "You explain the output of a sentiment analysis system. Use only the facts "
                        "given and repeat them faithfully. Do not add numbers or invent details. "
                        "Write exactly 2 short sentences in plain English."},
            {"role": "user",
             "content": "Facts from the analysis:\n" + facts_for(fused, post) +
                        "\n\nExplain why the system reached its final label."},
        ]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=70, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = _whole_sentences(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        if len(text) >= 30:
            return {"explanation": text, "source": "llm", "fallback": template}
    except Exception as e:  # model missing, offline, out of memory, etc.
        return {"explanation": template, "source": "template", "llm_error": str(e)}

    return {"explanation": template, "source": "template"}
