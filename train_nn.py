"""
Our own fusion network, trained from scratch on frozen-reader features.

Each reader's output becomes a token; a small transformer lets the tokens
attend to each other and a [CLS] token predicts the sentiment class.

  tokens:  CLS | CLIP text | tweet-RoBERTa text (+ its scalars) | CLIP image (+ its scalars)
           | text-image interaction (product of the two CLIP embeddings + cosine)

Modality dropout: during training each content token is randomly hidden, so the
model also works when a modality is missing (text-only or image-only posts).

Evaluated on exactly the same 5 splits as train.py so numbers are comparable.

    python train_nn.py
"""

import json
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from learned_fusion import image_scalars  # noqa: E402

torch.set_num_threads(4)
SEEDS = [0, 1, 2, 3, 4]
D = 128

d = np.load(os.path.join(HERE, "data", "mvsa_features.npz"))
rb = np.load(os.path.join(HERE, "data", "mvsa_roberta.npz"))
y_all_labels = d["text_label"]
agree = np.where(d["text_label"] == d["image_label"])[0]

img_val, img_conf = image_scalars(d["zs_probs"])
T1 = d["txt_emb"]
T2 = np.c_[rb["emb"], rb["probs"], d["sst_valence"], d["sst_conf"]]
I = np.c_[d["img_emb"], img_val, img_conf, d["zs_probs"]]
X = np.c_[d["txt_emb"] * d["img_emb"], d["cos"]]
GROUPS = [T1, T2, I, X]


class FusionNet(nn.Module):
    def __init__(self, dims, d_model=D, layers=2, heads=4, drop=0.3):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(k, d_model), nn.LayerNorm(d_model)) for k in dims])
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.kind = nn.Parameter(torch.randn(len(dims) + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(drop), nn.Linear(d_model, 3))

    def forward(self, xs, hide=None):
        toks = [p(x) for p, x in zip(self.proj, xs)]
        t = torch.stack(toks, 1)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.kind
        mask = None
        if hide is not None:  # True = hidden
            mask = torch.cat([torch.zeros(len(t), 1, dtype=torch.bool), hide], 1)
        return self.head(self.enc(t, src_key_padding_mask=mask)[:, 0])


def make_hide(n, p):
    h = torch.rand(n, 3) < p            # T1, T2, I
    h[h.all(1)] = False                 # never hide everything
    inter = h[:, 0] | h[:, 2] | h[:, 1] & h[:, 2]
    return torch.cat([h, inter[:, None]], 1)


def fit_predict(tr, va, te, y, seed, mod_drop):
    torch.manual_seed(seed)
    mu = [g[tr].mean(0) for g in GROUPS]
    sd = [g[tr].std(0) + 1e-6 for g in GROUPS]
    tens = [torch.tensor((g - m) / s, dtype=torch.float32) for g, m, s in zip(GROUPS, mu, sd)]
    yt = torch.tensor(y)
    net = FusionNet([g.shape[1] for g in GROUPS])
    counts = np.bincount(y[tr], minlength=3)
    w = torch.tensor(len(tr) / (3 * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.05)
    best, best_state, bad = -1, None, 0

    def predict(idx):
        net.eval()
        with torch.no_grad():
            return net([t[idx] for t in tens]).argmax(1).numpy()

    for epoch in range(80):
        net.train()
        perm = np.random.RandomState(seed * 1000 + epoch).permutation(tr)
        for s in range(0, len(perm), 64):
            b = perm[s:s + 64]
            hide = make_hide(len(b), mod_drop) if mod_drop > 0 else None
            loss = loss_fn(net([t[b] for t in tens], hide), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        f1 = f1_score(y[va], predict(va), average="macro")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 12:
                break
    net.load_state_dict(best_state)
    return predict(te)


results = {"Own fusion network": [], "Own fusion network, no modality dropout": []}
for seed in SEEDS:
    idx = agree
    tr, te = train_test_split(idx, test_size=0.2, stratify=y_all_labels[idx], random_state=seed)
    tr, va = train_test_split(tr, test_size=0.125, stratify=y_all_labels[tr], random_state=seed)
    for name, md in [("Own fusion network", 0.15), ("Own fusion network, no modality dropout", 0.0)]:
        pred = fit_predict(tr, va, te, y_all_labels, seed, md)
        yt = y_all_labels[te]
        results[name].append((accuracy_score(yt, pred), f1_score(yt, pred, average="macro")))
    print(f"seed {seed}: " + "  ".join(f"{k}: acc={v[-1][0]:.3f}" for k, v in results.items()), flush=True)

print(f"\n{'Model':<44}{'Accuracy':>16}{'Macro-F1':>16}")
summary = {}
for name, vals in results.items():
    a, f = np.array(vals).T
    summary[name] = {"accuracy_mean": a.mean(), "accuracy_std": a.std(),
                     "macro_f1_mean": f.mean(), "macro_f1_std": f.std()}
    print(f"{name:<44}{a.mean():>9.3f} +-{a.std():.3f}{f.mean():>9.3f} +-{f.std():.3f}")
print("\nreference: v2 Text+Image logistic regression  0.827 +-0.014   0.789 +-0.016  (train.py)")
with open(os.path.join(HERE, "results", "own_fusion_net.json"), "w") as fh:
    json.dump(summary, fh, indent=2)
