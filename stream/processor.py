"""
Stream processor on a Dask cluster (pure Python, no JVM).

Watches lake/landing/ for micro-batch files, fans each post out to Dask workers
that keep the Undertone models loaded, and appends the results to a Parquet table
partitioned by date and hour (lake/results/date=.../hour=.../*.parquet).

A finished batch file moves to lake/processed/. That folder is the checkpoint:
after a restart the processor carries on with the files still waiting and never
processes a batch twice. Per-batch throughput goes to lake/metrics.jsonl and the
live status to lake/state.json, which the web dashboard reads.

Workers: each Dask worker process holds one copy of the models (about 2 GB) and
runs several threads that share it. --workers auto picks as many processes as the
free memory allows; on a cluster, more machines can join the same scheduler.

    python stream/processor.py --workers auto --threads 3
"""

import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE = os.path.join(HERE, "lake")
GB_PER_WORKER = 2.2   # measured footprint of one worker with the text + image models loaded


def auto_workers():
    free_gb = psutil.virtual_memory().available / 2 ** 30
    return max(1, min(4, int((free_gb - 0.8) // GB_PER_WORKER)))


def write_state(lake, **fields):
    path = os.path.join(lake, "state.json")
    state = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                state = json.load(fh)
        except Exception:
            state = {}
    state.update(fields, updated=time.time())
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    os.replace(tmp, path)


def write_partitioned(df, results_dir, stem):
    """Append one batch to the lake, one file per date/hour partition. Files are
    written under a temporary name and renamed, so readers never see half a file."""
    stamps = pd.to_datetime(df["processed_ts"], unit="s", utc=True)
    df = df.assign(_date=stamps.dt.strftime("%Y-%m-%d"), _hour=stamps.dt.strftime("%H"))
    written = []
    for (date, hour), part in df.groupby(["_date", "_hour"]):
        folder = os.path.join(results_dir, f"date={date}", f"hour={hour}")
        os.makedirs(folder, exist_ok=True)
        final = os.path.join(folder, f"{stem}.parquet")
        table = pa.Table.from_pandas(part.drop(columns=["_date", "_hour"]), preserve_index=False)
        pq.write_table(table, final + ".tmp", compression="zstd")
        os.replace(final + ".tmp", final)
        written.append(final)
    return written


def run(workers="auto", threads=3, lake=LAKE, poll=0.5, idle_exit=None, on_ready=None):
    from dask.distributed import Client, LocalCluster

    landing = os.path.join(lake, "landing")
    processed = os.path.join(lake, "processed")
    results = os.path.join(lake, "results")
    for d in (landing, processed, results):
        os.makedirs(d, exist_ok=True)

    n_workers = auto_workers() if workers == "auto" else int(workers)
    os.environ["PYTHONPATH"] = os.path.join(HERE, "stream") + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("UNDERTONE_TORCH_THREADS", str(max(1, (os.cpu_count() or 4) // (n_workers * max(1, threads)))))
    sys.path.insert(0, os.path.join(HERE, "stream"))
    import stream_tasks

    cluster = LocalCluster(n_workers=n_workers, threads_per_worker=threads, processes=True,
                           dashboard_address="127.0.0.1:8787", memory_limit=None)
    client = Client(cluster)
    print(f"processor: {n_workers} worker(s) x {threads} threads, Dask dashboard {client.dashboard_link}", flush=True)
    write_state(lake, running=True, phase="loading models", workers=n_workers, threads=threads,
                dashboard=client.dashboard_link, started=time.time(), processed=0, batches=0)

    warm = client.run(stream_tasks.warm_up)
    print(f"processor: models loaded on {len(warm)} worker(s) in {max(warm.values()):.1f}s", flush=True)
    write_state(lake, phase="streaming")
    if on_ready:
        on_ready()

    total, n_batches, idle_since = 0, 0, time.time()
    try:
        while True:
            files = sorted(f for f in glob.glob(os.path.join(landing, "batch-*.jsonl")))
            if not files:
                done = os.path.exists(os.path.join(landing, "_DONE"))
                if done or (idle_exit and time.time() - idle_since > idle_exit):
                    break
                write_state(lake, backlog=0)
                time.sleep(poll)
                continue
            idle_since = time.time()
            path = files[0]
            with open(path, encoding="utf-8") as fh:
                events = [json.loads(line) for line in fh if line.strip()]
            t0 = time.time()
            futures = client.map(stream_tasks.analyse, events, pure=False)
            rows = client.gather(futures)
            took = time.time() - t0
            df = pd.DataFrame(rows)
            stem = os.path.splitext(os.path.basename(path))[0]
            write_partitioned(df, results, stem)
            os.replace(path, os.path.join(processed, os.path.basename(path)))
            total += len(rows)
            n_batches += 1
            backlog = len(glob.glob(os.path.join(landing, "batch-*.jsonl")))
            metric = {"batch": stem, "posts": len(rows), "seconds": round(took, 3),
                      "posts_per_s": round(len(rows) / took, 2) if took else None,
                      "median_latency_s": float(df["latency_s"].median()), "backlog_batches": backlog,
                      "errors": int(df["error"].notna().sum()), "at": time.time()}
            with open(os.path.join(lake, "metrics.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(metric) + "\n")
            write_state(lake, processed=total, batches=n_batches, backlog=backlog, last_batch=metric)
            print(f"processor: batch {n_batches:>3}  {len(rows):>2} posts in {took:5.2f}s "
                  f"({metric['posts_per_s']:.1f}/s)  backlog {backlog}", flush=True)
    finally:
        write_state(lake, running=False, phase="stopped", stopped=time.time(), processed=total, batches=n_batches)
        client.close()
        cluster.close()
    return total, n_batches


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dask stream processor for Undertone")
    ap.add_argument("--workers", default="auto", help="worker processes, or 'auto' from free memory")
    ap.add_argument("--threads", type=int, default=3, help="threads per worker (share one copy of the models)")
    ap.add_argument("--lake", default=LAKE)
    ap.add_argument("--idle-exit", type=float, default=None, help="stop after this many idle seconds")
    a = ap.parse_args()
    run(a.workers, a.threads, a.lake, idle_exit=a.idle_exit)
