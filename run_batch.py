"""
Batch runner: reads posts from a JSONL file, writes one result per line to an
output JSONL file, and reports throughput. This is the unit of work you scale
out; see README ("Scaling to big data") for running it on Spark or Kafka.

Input line format (every field optional, but at least one modality needed):
    {"id": "p1", "text": "...", "image_path": "...", "audio_path": "..."}

    python run_batch.py posts.jsonl results.jsonl [--llm]
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf_cache"))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from pipeline import analyze_post  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--llm", action="store_true", help="generate LLM explanations (slow)")
    args = ap.parse_args()

    n, failed, t0 = 0, 0, time.time()
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            post = json.loads(line)
            base = os.path.dirname(os.path.abspath(args.input))
            for key in ("image_path", "audio_path"):
                if post.get(key) and not os.path.isabs(post[key]):
                    post[key] = os.path.join(base, post[key])
            try:
                res = analyze_post(post.get("text"), post.get("image_path"), post.get("audio_path"),
                                   use_llm=args.llm, post_id=post.get("id"))
            except Exception as e:
                res = {"id": post.get("id"), "label": "ERROR", "error": str(e)}
                failed += 1
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            n += 1

    dt = time.time() - t0
    print(f"{n} posts in {dt:.1f}s ({n / dt:.2f} posts/s), {failed} failed -> {args.output}")


if __name__ == "__main__":
    main()
