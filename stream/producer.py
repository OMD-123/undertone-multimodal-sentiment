"""
Simulated social-media firehose. Replays MVSA tweets (caption + photo), optionally
with a voice clip, as a stream of posts at a fixed rate.

Every --interval seconds it writes one micro-batch file (JSON Lines) into
lake/landing/, the way a message broker hands consumers batches of messages. Each
file is written under a temporary name and then renamed, so the processor never
reads a half-written batch. When the run ends it drops lake/landing/_DONE.

Real social media feeds need API access; this replay stands in for one.

    python stream/producer.py --rate 4 --minutes 2
"""

import argparse
import glob
import json
import os
import random
import time
import uuid
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MVSA = os.path.join(HERE, "data", "mvsa_single", "MVSA_Single")
LAKE = os.path.join(HERE, "lake")
NAMES = {"negative": "NEGATIVE", "neutral": "NEUTRAL", "positive": "POSITIVE"}


def load_posts():
    posts = []
    with open(os.path.join(MVSA, "labelResultAll.txt"), encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            i, lab = line.strip().split("\t")
            t, g = lab.split(",")
            posts.append((int(i), NAMES[t], NAMES[g]))
    return posts


def read_caption(i):
    with open(os.path.join(MVSA, "data", f"{i}.txt"), encoding="utf-8", errors="ignore") as fh:
        return fh.read().strip()


def main():
    ap = argparse.ArgumentParser(description="Replay MVSA tweets as a stream of posts")
    ap.add_argument("--rate", type=float, default=4.0, help="posts per second")
    ap.add_argument("--minutes", type=float, default=2.0, help="how long to stream")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds per micro-batch")
    ap.add_argument("--audio-share", type=float, default=0.0, help="fraction of posts that also carry a voice clip")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lake", default=LAKE)
    args = ap.parse_args()

    landing = os.path.join(args.lake, "landing")
    os.makedirs(landing, exist_ok=True)
    done_marker = os.path.join(landing, "_DONE")
    if os.path.exists(done_marker):
        os.remove(done_marker)

    rng = random.Random(args.seed)
    posts = load_posts()
    rng.shuffle(posts)
    clips = sorted(glob.glob(os.path.join(HERE, "samples", "speech_*.wav")))
    total = int(round(args.rate * args.minutes * 60))
    per_batch = max(1, int(round(args.rate * args.interval)))

    sent, batch_no, t0 = 0, 0, time.time()
    while sent < total:
        n = min(per_batch, total - sent)
        now = time.time()
        lines = []
        for k in range(n):
            pid, gold_text, gold_image = posts[(sent + k) % len(posts)]
            ev = {
                "id": uuid.uuid4().hex[:12],
                "source_id": pid,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "ingest_ts": now,
                "text": read_caption(pid),
                "image_path": os.path.join(MVSA, "data", f"{pid}.jpg"),
                "audio_path": rng.choice(clips) if clips and rng.random() < args.audio_share else None,
                "gold_text": gold_text,
                "gold_image": gold_image,
            }
            lines.append(json.dumps(ev, ensure_ascii=False))
        name = f"batch-{int(now * 1000)}-{batch_no:05d}.jsonl"
        tmp = os.path.join(landing, "." + name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        os.replace(tmp, os.path.join(landing, name))
        sent += n
        batch_no += 1
        time.sleep(max(0.0, t0 + batch_no * args.interval - time.time()))

    open(done_marker, "w").close()
    print(f"producer: {sent} posts in {batch_no} batches over {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
