"""
One command for the whole streaming demo: starts the producer (replayed tweets)
and the Dask stream processor together, and stops when the stream has drained.

    python stream/run_stream.py --rate 4 --minutes 2            # keeps earlier results
    python stream/run_stream.py --rate 4 --minutes 2 --fresh    # empties the lake first

Results: lake/results/ (Parquet). Live view: the "Live stream" section of the web
app (python app.py) and the Dask dashboard at http://127.0.0.1:8787 while it runs.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "stream"))

from processor import LAKE, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Run the Undertone streaming pipeline")
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--audio-share", type=float, default=0.0)
    ap.add_argument("--workers", default="auto")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--fresh", action="store_true", help="delete earlier stream results first")
    a = ap.parse_args()

    if a.fresh and os.path.isdir(LAKE):
        shutil.rmtree(LAKE)
    os.makedirs(os.path.join(LAKE, "landing"), exist_ok=True)
    done = os.path.join(LAKE, "landing", "_DONE")
    if os.path.exists(done):
        os.remove(done)

    procs = []

    def start_producer():          # only once every worker has its models loaded
        procs.append(subprocess.Popen([sys.executable, os.path.join(HERE, "stream", "producer.py"),
                                       "--rate", str(a.rate), "--minutes", str(a.minutes),
                                       "--interval", str(a.interval), "--audio-share", str(a.audio_share)]))
        started.append(time.time())

    started = []
    try:
        total, batches = run(a.workers, a.threads, LAKE, on_ready=start_producer)
    finally:
        for pr in procs:
            pr.wait(timeout=60)
    took = time.time() - started[0] if started else 0
    print(f"stream: {total} posts in {batches} batches over {took:.0f}s of streaming; "
          f"results in {os.path.join(LAKE, 'results')}")


if __name__ == "__main__":
    main()
