"""
Voice-tone sentiment: how the speech SOUNDS (angry, sad, happy, flat), independent
of the words. A frozen wav2vec2 encoder turns the waveform into an embedding and a
classifier trained on acted speech-emotion recordings (see train_voice.py) maps it to
negative / neutral / positive probabilities.
"""

import os
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD_PATH = os.path.join(HERE, "..", "models", "voice_head.joblib")
SR = 16000
MAX_S = 5.0


@lru_cache(maxsize=1)
def _load():
    if not os.path.exists(HEAD_PATH):
        return None
    import joblib
    from transformers import AutoFeatureExtractor, Wav2Vec2Model
    head = joblib.load(HEAD_PATH)
    fe = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    enc = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").eval()
    return head, fe, enc


def available() -> bool:
    return os.path.exists(HEAD_PATH)


def voice_probs(y: np.ndarray, sr: int = SR):
    """Probabilities [negative, neutral, positive] from the waveform, or None if the
    voice model has not been trained or the clip is too short."""
    loaded = _load()
    if loaded is None:
        return None
    import librosa
    import torch
    head, fe, enc = loaded
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < 0.4 * SR:
        return None
    if len(y) > MAX_S * SR:
        s = (len(y) - int(MAX_S * SR)) // 2
        y = y[s:s + int(MAX_S * SR)]
    with torch.no_grad():
        hs = enc(**fe(y, sampling_rate=SR, return_tensors="pt"), output_hidden_states=True).hidden_states
    feat = np.concatenate([hs[l][0].mean(0).numpy() for l in head["layers"]])[None]
    return head["model"].predict_proba(feat)[0]
