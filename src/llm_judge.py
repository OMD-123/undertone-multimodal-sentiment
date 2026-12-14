"""
Intended-sentiment reader based on a small instruction-tuned LLM with a few
worked examples. Unlike the trained classifier it can use pragmatics: sarcasm,
negation, contrast between clauses and slang.

Instead of generating text, it scores the model's probability of each answer
word (negative / neutral / positive / mixed) from a single forward pass, so the
output is a proper probability distribution.

The worked examples below are written for this project and are not taken from
any evaluation set.
"""

import copy
import os
from functools import lru_cache

import numpy as np

MODEL_NAME = os.environ.get("SENTIMENT_LLM", "Qwen/Qwen2.5-1.5B-Instruct")
LABELS = ["negative", "neutral", "positive", "mixed"]

SYSTEM = (
    "You judge the sentiment a writer intends in a short social media text. "
    "Read for intent, not surface words: sarcasm and irony usually mean the opposite of the "
    "literal words, negations flip meaning, and slang can be positive. "
    "Answer with exactly one word: negative, neutral, positive, or mixed. "
    "Use mixed only when the text clearly contains both a positive and a negative opinion."
)

SHOTS = [
    ("Oh fantastic, my flight got cancelled again.", "negative"),
    ("Camera is excellent but the battery dies by noon.", "mixed"),
    ("The package arrived on Tuesday.", "neutral"),
    ("Couldn't have asked for a better team.", "positive"),
    ("Loving this rain while my laptop is dead and I'm stuck outside.", "negative"),
    ("Honestly can't believe how good this turned out!", "positive"),
    ("Not the worst coffee I've had.", "neutral"),
    ("So impressed by how long this line is. Really great use of my Saturday.", "negative"),
    ("This gig was sick, best night of the year!", "positive"),
    ("The staff were lovely, although the room was freezing and the wifi never worked.", "mixed"),
]


@lru_cache(maxsize=1)
def _load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).eval()
    ids = [tok.encode(w, add_special_tokens=False)[0] for w in LABELS]
    if len(set(ids)) != len(ids):
        raise RuntimeError("answer words share a first token for this tokenizer")

    messages = [{"role": "system", "content": SYSTEM}]
    for text, label in SHOTS:
        messages += [{"role": "user", "content": f"Text: {text}"},
                     {"role": "assistant", "content": label}]
    prefix = tok.apply_chat_template(messages, tokenize=False)
    prefix_ids = tok(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        out = model(input_ids=prefix_ids, use_cache=True)
    return tok, model, ids, prefix, prefix_ids, out.past_key_values


def judge_probs(text: str) -> np.ndarray:
    """Probabilities over [negative, neutral, positive, mixed]."""
    import torch
    tok, model, ids, prefix, prefix_ids, cache = _load()
    messages = [{"role": "system", "content": SYSTEM}]
    for t, label in SHOTS:
        messages += [{"role": "user", "content": f"Text: {t}"},
                     {"role": "assistant", "content": label}]
    messages.append({"role": "user", "content": f"Text: {text.strip()[:500]}"})
    full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not full.startswith(prefix):
        raise RuntimeError("chat template prefix mismatch")
    new_ids = tok(full[len(prefix):], return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        out = model(input_ids=new_ids, past_key_values=copy.deepcopy(cache), use_cache=True)
    logits = out.logits[0, -1, ids]
    return torch.softmax(logits.float(), dim=-1).numpy()
