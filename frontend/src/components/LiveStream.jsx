import { Fragment, useRef } from "react";
import { useStreamSummary } from "../hooks.js";

const LABELS = ["POSITIVE", "NEUTRAL", "NEGATIVE", "MIXED"];

function ago(ts) {
  const s = Math.max(0, Date.now() / 1000 - ts);
  return s < 90 ? Math.round(s) + " s ago" : Math.round(s / 60) + " min ago";
}

function Tile({ value, label }) {
  return <div className="tile"><b>{value}</b><span>{label}</span></div>;
}

function statePill(st) {
  if (st.running && st.phase === "streaming") return ["pill ready", "streaming · backlog " + (st.backlog || 0)];
  if (st.running) return ["pill", st.phase || "starting"];
  if (st.stopped) return ["pill", "stopped · " + ago(st.stopped)];
  return ["pill", "no stream yet"];
}

function Timeline({ buckets }) {
  let max = 1;
  for (const b of buckets) {
    let n = 0;
    for (const k in b) if (k !== "t") n += b[k];
    max = Math.max(max, n);
  }
  return (
    <div className="tl" id="stTimeline">
      {buckets.map((b) => {
        let other = 0;
        for (const k in b) if (k !== "t" && !LABELS.includes(k)) other += b[k];
        return (
          <div className="col" key={b.t} title={new Date(b.t * 1000).toLocaleTimeString()}>
            {LABELS.filter((k) => b[k]).map((k) => <i key={k} className={k} style={{ height: (b[k] / max) * 100 + "%" }} />)}
            {other > 0 && <i className="other" style={{ height: (other / max) * 100 + "%" }} />}
          </div>
        );
      })}
    </div>
  );
}

function chipClass(label) {
  return label === "POSITIVE" ? "positive" : label === "NEGATIVE" ? "negative" : "neutral";
}

export default function LiveStream() {
  const ref = useRef(null);
  const d = useStreamSummary(ref);
  const st = (d && d.state) || {};
  const [pillCls, pillText] = statePill(st);
  const ok = d && d.available;

  return (
    <section className="sec" id="stream" ref={ref}>
      <div className="sec-head">
        <p className="label">Big data · live stream</p>
        <h2 className="big">Posts flowing through a cluster</h2>
        <p>A replayed stream of real tweets with photos is processed by Dask workers that keep the models loaded. Results land in a Parquet lake partitioned by date and hour, and this panel queries it with DuckDB every two seconds. No Java, no database server.</p>
      </div>
      <div className="streamgrid">
        <div className="card">
          <h3><span>Stream</span><span className={pillCls} id="stState"><i></i><span>{pillText}</span></span></h3>
          <div className="tiles" id="stTiles">
            {!ok ? <Tile value="0" label="posts processed" /> : (
              <Fragment>
                <Tile value={d.posts.toLocaleString()} label="posts processed" />
                <Tile value={d.posts_per_s_last_minute.toFixed(1)} label="posts / s, last minute" />
                <Tile value={(st.workers || "?") + " × " + (st.threads || "?")} label="workers × threads" />
                <Tile value={d.compute_median_s.toFixed(2) + " s"} label="median compute / post" />
                <Tile value={d.latency_median_s.toFixed(1) + " s"} label="median end-to-end latency" />
                <Tile value={d.latency_p95_s.toFixed(1) + " s"} label="95th percentile latency" />
                <Tile value={Math.round(d.conflict_share * 100) + "%"} label="signals conflict" />
                <Tile value={d.files + " / " + d.partitions} label="Parquet files / partitions" />
              </Fragment>
            )}
          </div>
          <p className="label sub">Posts per 10 seconds, by label</p>
          {ok ? <Timeline buckets={d.timeline} /> : <div className="tl" id="stTimeline"><p className="empty-s">No data yet.</p></div>}
          <div className="tl-legend">
            <span><i className="lg-pos"></i>positive</span><span><i className="lg-neu"></i>neutral</span>
            <span><i className="lg-neg"></i>negative</span><span><i className="lg-mix"></i>mixed</span>
          </div>
        </div>
        <div className="card">
          <h3><span>Latest posts</span><span className="hint" id="stLake" style={{ margin: 0 }}>{ok ? "updated " + ago(d.last_ts) : ""}</span></h3>
          <div id="stLatest">
            {!ok ? <p className="empty-s">Start a stream to see posts arrive here.</p> : d.latest.map((p, i) => (
              <div className="post" key={p.id || i}>
                <span className={"chip " + chipClass(p.label)}>{(p.label || "?").toLowerCase()}</span>
                <span className="t">{p.text || "(no caption)"}</span>
                <span className="m">
                  {(p.image ? "img " : "") + (p.audio ? "voice " : "") + p.latency_s.toFixed(1) + " s"}
                  {p.conflict && <><br /><span className="cf">conflict</span></>}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="code st-run">
        <div className="code-head"><span>run the stream</span><b id="stDash">{st.running && st.dashboard ? "dask dashboard: " + st.dashboard : "dask dashboard: not running"}</b></div>
        <div className="code-body">
          <div className="ln"><span className="tk-c"># replay tweets at 2 posts per second for 3 minutes, starting from an empty lake</span></div>
          <div className="ln"><span className="tk-k">python</span> stream/run_stream.py --rate 2 --minutes 3 --fresh</div>
          <div className="ln">&nbsp;</div>
          <div className="ln"><span className="tk-c"># query the Parquet lake yourself</span></div>
          <div className="ln"><span className="tk-k">python</span> stream/analytics.py</div>
        </div>
      </div>
    </section>
  );
}
