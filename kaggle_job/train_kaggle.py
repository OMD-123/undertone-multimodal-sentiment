"""
End-to-end fine-tuning of the text AND image encoders together, on Kaggle's GPU.

  text  : tweet-RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest), fine-tuned
  image : CLIP ViT-B/32 (both towers), fine-tuned
  head  : MLP on [RoBERTa CLS, RoBERTa class logits, CLIP image, CLIP text, image*text]

Evaluated on the same 5 train/val/test splits as the local experiments (agreeing
MVSA-Single tweets only), so results are directly comparable with the frozen-feature
models. Finally trains one model on all agreeing tweets and saves its weights.

Outputs (in /kaggle/working): finetune_results.json, finetune_final.pt
"""

import copy
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, CLIPModel,
                          CLIPProcessor, get_linear_schedule_with_warmup)

assert torch.cuda.is_available(), "No GPU: enable a GPU accelerator for this kernel."
dev = torch.device("cuda")
ROB = "cardiffnlp/twitter-roberta-base-sentiment-latest"
CLIP = "openai/clip-vit-base-patch32"
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, BATCH = 6, 32
OUT = "/kaggle/working"

# ---------------- data ----------------
label_file = glob.glob("/kaggle/input/**/labelResultAll.txt", recursive=True)[0]
root = os.path.join(os.path.dirname(label_file), "data")
LAB = {"negative": 0, "neutral": 1, "positive": 2}
rows = []
for line in open(label_file, encoding="utf-8").read().strip().split("\n")[1:]:
    i, lab = line.strip().split("\t")
    t, g = lab.split(",")
    rows.append((int(i), LAB[t], LAB[g]))
ids = np.array([r[0] for r in rows])
text_y = np.array([r[1] for r in rows])
image_y = np.array([r[2] for r in rows])
agree = np.where(text_y == image_y)[0]
print(f"{len(rows)} tweets, {len(agree)} agreeing", flush=True)


def clean(t):
    return " ".join("@user" if w.startswith("@") and len(w) > 1 else "http" if w.startswith("http") else w
                    for w in t.strip().split(" ")) or "."


texts = [open(os.path.join(root, f"{i}.txt"), encoding="utf-8", errors="ignore").read() for i in ids]
rob_tok = AutoTokenizer.from_pretrained(ROB)
clip_proc = CLIPProcessor.from_pretrained(CLIP)
rob_enc = rob_tok([clean(t) for t in texts], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
clip_enc = clip_proc.tokenizer([t.strip() or "." for t in texts], padding="max_length", truncation=True,
                               max_length=77, return_tensors="pt")
t0 = time.time()
pix = torch.empty(len(ids), 3, 224, 224, dtype=torch.float16)
for k, i in enumerate(ids):
    img = Image.open(os.path.join(root, f"{i}.jpg")).convert("RGB")
    pix[k] = clip_proc.image_processor(img, return_tensors="pt")["pixel_values"][0].half()
print(f"images preprocessed in {time.time() - t0:.0f}s", flush=True)
Y = torch.tensor(text_y)


# ---------------- model ----------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.rob = AutoModelForSequenceClassification.from_pretrained(ROB)
        self.clip = CLIPModel.from_pretrained(CLIP)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(768 + 3 + 512 * 3, 512), nn.GELU(),
                                  nn.Dropout(0.3), nn.Linear(512, 3))

    def forward(self, b):
        r = self.rob(input_ids=b["rid"], attention_mask=b["rmask"], output_hidden_states=True)
        cls = r.hidden_states[-1][:, 0]
        c = self.clip(input_ids=b["cid"], attention_mask=b["cmask"], pixel_values=b["pix"])
        ie, te = F.normalize(c.image_embeds, dim=-1), F.normalize(c.text_embeds, dim=-1)
        return self.head(torch.cat([cls, r.logits.softmax(-1), ie, te, ie * te], 1))


def batch(idx):
    idx = torch.as_tensor(idx)
    return {"rid": rob_enc["input_ids"][idx].to(dev), "rmask": rob_enc["attention_mask"][idx].to(dev),
            "cid": clip_enc["input_ids"][idx].to(dev), "cmask": clip_enc["attention_mask"][idx].to(dev),
            "pix": pix[idx].to(dev).float()}


net = Net().to(dev)
init_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def evaluate(model, idx):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(idx), 64):
            out.append(model(batch(idx[s:s + 64])).argmax(1).cpu())
    return torch.cat(out).numpy()


def train(tr, va, te, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net.load_state_dict(init_state)
    counts = np.bincount(text_y[tr], minlength=3)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (3 * counts), dtype=torch.float32, device=dev),
                                  label_smoothing=0.1)
    groups = [{"params": net.rob.parameters(), "lr": 2e-5}, {"params": net.clip.parameters(), "lr": 1e-5},
              {"params": net.head.parameters(), "lr": 5e-4}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(tr) / BATCH))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler()
    best, best_te, best_epoch = -1, None, 0
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr)
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(net(batch(b)), Y[b].to(dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        if va is not None:
            f1 = f1_score(text_y[va], evaluate(net, va), average="macro")
            if f1 > best:
                best, best_epoch = f1, ep + 1
                best_te = evaluate(net, te) if te is not None else None
            print(f"  seed {seed} epoch {ep + 1}: val macro-F1 {f1:.3f}", flush=True)
    return best_te, best_epoch


# ---------------- 5-split evaluation ----------------
results, epochs_used = [], []
for seed in SEEDS:
    tr, te = train_test_split(agree, test_size=0.2, stratify=text_y[agree], random_state=seed)
    tr, va = train_test_split(tr, test_size=0.125, stratify=text_y[tr], random_state=seed)
    pred, best_ep = train(tr, va, te, seed)
    acc = accuracy_score(text_y[te], pred)
    f1 = f1_score(text_y[te], pred, average="macro")
    results.append((acc, f1))
    epochs_used.append(best_ep)
    print(f"seed {seed}: test acc={acc:.3f} macro-F1={f1:.3f} (best epoch {best_ep})", flush=True)

a, f = np.array(results).T
summary = {"Fine-tuned RoBERTa + CLIP end to end": {
    "accuracy_mean": float(a.mean()), "accuracy_std": float(a.std()),
    "macro_f1_mean": float(f.mean()), "macro_f1_std": float(f.std())},
    "per_seed": [{"acc": float(x), "f1": float(y)} for x, y in results], "best_epochs": epochs_used,
    "settings": {"epochs": EPOCHS, "batch": BATCH, "lr_roberta": 2e-5, "lr_clip": 1e-5, "lr_head": 5e-4}}
print(f"\nTEST over {len(SEEDS)} splits: acc {a.mean():.3f} +-{a.std():.3f}   macro-F1 {f.mean():.3f} +-{f.std():.3f}")
json.dump(summary, open(os.path.join(OUT, "finetune_results.json"), "w"), indent=2)

# ---------------- final model on all agreeing tweets ----------------
final_epochs = int(np.median(epochs_used))
train(agree, None, None, 123, epochs=final_epochs)
torch.save({"state": {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()},
            "epochs": final_epochs}, os.path.join(OUT, "finetune_final.pt"))
print("saved final model", flush=True)
