"""
Analytics over the Parquet lake with DuckDB (SQL straight on the files, no
database server). Used by the web app's /api/stream endpoint.

    python stream/analytics.py        # prints the current summary
"""

import glob
import json
import os
import time

import duckdb

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE = os.path.join(HERE, "lake")


def _state(lake):
    path = os.path.join(lake, "state.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def summary(lake=LAKE, bucket_s=10, buckets=36, latest=8):
    state = _state(lake)
    files = glob.glob(os.path.join(lake, "results", "date=*", "hour=*", "*.parquet"))
    if not files:
        return {"available": False, "state": state}

    pattern = os.path.join(lake, "results", "*", "*", "*.parquet").replace("\\", "/")
    con = duckdb.connect()
    con.execute(f"CREATE VIEW r AS SELECT * FROM read_parquet('{pattern}', hive_partitioning = true, union_by_name = true)")
    n, lat_med, lat_p95, comp_med, conflict, sarcasm, first_ts, last_ts, errors, with_audio = con.execute("""
        SELECT count(*), median(latency_s), quantile_cont(latency_s, 0.95), median(compute_s),
               avg(CASE WHEN signals_conflict THEN 1.0 ELSE 0.0 END),
               avg(CASE WHEN sarcasm_likely THEN 1.0 ELSE 0.0 END),
               min(processed_ts), max(processed_ts),
               count(*) FILTER (WHERE error IS NOT NULL), count(*) FILTER (WHERE has_audio)
        FROM r""").fetchone()
    labels = dict(con.execute("SELECT label, count(*) FROM r GROUP BY 1 ORDER BY 2 DESC").fetchall())
    recent = con.execute("SELECT count(*) FROM r WHERE processed_ts >= ? - 60", [last_ts]).fetchone()[0]
    span = max(1e-9, min(60.0, last_ts - first_ts))
    rows = con.execute(f"""
        SELECT CAST(floor(processed_ts / {bucket_s}) * {bucket_s} AS BIGINT) AS b, label, count(*)
        FROM r WHERE processed_ts >= ? GROUP BY 1, 2 ORDER BY 1""", [last_ts - bucket_s * buckets]).fetchall()
    timeline = {}
    for b, label, c in rows:
        timeline.setdefault(b, {})[label] = c
    newest = con.execute(f"""
        SELECT ts, text, label, confidence, signals_conflict, has_image, has_audio, latency_s
        FROM r ORDER BY processed_ts DESC LIMIT {int(latest)}""").fetchall()
    partitions = con.execute("SELECT count(DISTINCT date || '/' || hour) FROM r").fetchone()[0]
    con.close()
    return {
        "available": True,
        "state": state,
        "posts": n,
        "files": len(files),
        "partitions": partitions,
        "labels": labels,
        "posts_per_s_last_minute": round(recent / span, 2),
        "latency_median_s": round(lat_med or 0, 2),
        "latency_p95_s": round(lat_p95 or 0, 2),
        "compute_median_s": round(comp_med or 0, 2),
        "conflict_share": round(conflict or 0, 3),
        "sarcasm_share": round(sarcasm or 0, 3),
        "errors": errors,
        "with_audio": with_audio,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "bucket_s": bucket_s,
        "timeline": [{"t": b, **v} for b, v in sorted(timeline.items())],
        "latest": [{"ts": t, "text": tx, "label": lb, "confidence": cf, "conflict": cn, "image": im, "audio": au,
                    "latency_s": lt} for t, tx, lb, cf, cn, im, au, lt in newest],
        "generated": time.time(),
    }


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, default=str))
