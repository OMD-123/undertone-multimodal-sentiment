"""
Voice-tone features from four acted speech-emotion collections (RAVDESS, CREMA-D,
SAVEE, TESS). Each clip is turned into a frozen wav2vec2 embedding (mean-pooled
hidden states of several layers). The emotion is mapped to a sentiment class:

  negative: angry, disgust, fear, sad     positive: happy     neutral: neutral, calm
  (surprise is dropped: it can be pleasant or unpleasant)

Saves data/voice_features.npz with feat, label (0/1/2), emotion, dataset, speaker.
CREMA-D and TESS are randomly subsampled to keep CPU time reasonable.
"""

import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np  # noqa: E402

ROOT = os.path.join(HERE, "data", "voice", "sers")
SR = 16000
MAX_S = 5.0
LAYERS = [3, 6, 9, 12]
CAPS = {"Crema": 2200, "Tess": 1400, "Ravdess": None, "Savee": None}
SENT = {"angry": 0, "disgust": 0, "fear": 0, "sad": 0, "neutral": 1, "calm": 1, "happy": 2}
RAV = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry", "06": "fear", "07": "disgust", "08": "surprise"}
CREMA = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
SAVEE = {"a": "angry", "d": "disgust", "f": "fear", "h": "happy", "n": "neutral", "sa": "sad", "su": "surprise"}


def parse(dataset, path):
    """Returns (emotion, speaker) or None to skip."""
    name = os.path.splitext(os.path.basename(path))[0]
    if dataset == "Ravdess":
        p = name.split("-")
        return RAV[p[2]], "rav" + p[6]
    if dataset == "Crema":
        p = name.split("_")
        return CREMA.get(p[2]), "crema" + p[0]
    if dataset == "Savee":
        spk, code = name.split("_")
        return SAVEE.get(code.rstrip("0123456789")), "savee" + spk
    if dataset == "Tess":
        spk, _, emo = name.split("_")[0], None, name.split("_")[-1]
        return {"angry": "angry", "disgust": "disgust", "fear": "fear", "happy": "happy",
                "neutral": "neutral", "sad": "sad"}.get(emo), "tess" + spk
    return None


def main():
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, Wav2Vec2Model

    rng = np.random.RandomState(0)
    items = []
    for ds, cap in CAPS.items():
        files = sorted(glob.glob(os.path.join(ROOT, ds, "**", "*.wav"), recursive=True))
        rows = []
        for f in files:
            r = parse(ds, f)
            if r and r[0] in SENT:
                rows.append((ds, f, r[0], r[1]))
        if cap and len(rows) > cap:
            rows = [rows[i] for i in rng.choice(len(rows), cap, replace=False)]
        print(f"{ds}: {len(rows)} clips used", flush=True)
        items += rows

    fe = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").eval()
    feats, t0 = [], time.time()
    for k, (ds, f, emo, spk) in enumerate(items):
        y, _ = librosa.load(f, sr=SR, mono=True, duration=None)
        y, _ = librosa.effects.trim(y, top_db=30)
        if len(y) > MAX_S * SR:
            s = (len(y) - int(MAX_S * SR)) // 2
            y = y[s:s + int(MAX_S * SR)]
        inp = fe(y, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            hs = model(**inp, output_hidden_states=True).hidden_states
        feats.append(np.concatenate([hs[l][0].mean(0).numpy() for l in LAYERS]))
        if k % 200 == 0:
            print(f"{k}/{len(items)}  {(k + 1) / (time.time() - t0):.1f} clips/s", flush=True)

    np.savez_compressed(
        os.path.join(HERE, "data", "voice_features.npz"),
        feat=np.array(feats, dtype=np.float32),
        label=np.array([SENT[e] for _, _, e, _ in items]),
        emotion=np.array([e for _, _, e, _ in items]),
        dataset=np.array([d for d, _, _, _ in items]),
        speaker=np.array([s for _, _, _, s in items]),
    )
    print(f"saved {len(items)} clips in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
