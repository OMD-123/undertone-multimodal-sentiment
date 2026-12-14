import { useMemo } from "react";
import { FLOW, HARD, LIMITS } from "../data.js";
import { pct } from "../lib.js";

export function Stats({ metrics }) {
  const st = (metrics && metrics.stats) || {};
  return (
    <div className="stats">
      <div className="wrap">
        <p className="label">Measured on held-out data, not on the training set</p>
        <div className="stat-row">
          <div className="stat hl"><b id="stThree">{st.three_way ? pct(st.three_way) : "82.7%"}</b><span>three-way accuracy on tweets: negative, neutral, positive</span></div>
          <div className="stat"><b id="stBinary">{st.pos_vs_neg ? pct(st.pos_vs_neg) : "89.5%"}</b><span>positive vs negative, neutral tweets left out</span></div>
          <div className="stat"><b id="stVoice">{st.voice_unseen_speakers ? pct(st.voice_unseen_speakers) : "76.3%"}</b><span>voice tone on speakers the model never heard</span></div>
        </div>
      </div>
    </div>
  );
}

export function Demo() {
  return (
    <section className="sec" id="demo">
      <div className="sec-head">
        <p className="label">See it in action</p>
        <h2 className="big">One post, from upload to evidence</h2>
        <p>A real recording of Undertone: a sarcastic caption, a gloomy photo and a voice clip go in; the verdict, the signals that conflict and a timed run trace come out.</p>
      </div>
      <figure className="video-frame">
        <img id="demoGif" src="/static/media/demo.gif?v=4" width="800" height="500" loading="lazy" decoding="async"
          alt="Screen recording: a caption is typed, a photo and a voice clip are dropped in, Analyse is pressed and the result appears" />
      </figure>
      <p className="demo-note">
        Recorded from the running app · plays 1.6× faster than real time · <a href="/static/media/demo.mp4?v=4" download>download as MP4</a>
      </p>
    </section>
  );
}

/** fixed pattern of black squares on the blue band, denser towards the right edge */
function Pixels() {
  const cells = useMemo(() => {
    let seed = 7;
    const rnd = () => { seed = (seed * 9301 + 49297) % 233280; return seed / 233280; };
    const out = [];
    for (let c = 0; c < 16; c++) for (let r = 0; r < 19; r++) {
      if (rnd() < Math.pow(c / 15, 2.2) * 0.75) out.push([c, r]);
    }
    return out;
  }, []);
  return (
    <div className="pixels" id="pixels" aria-hidden="true">
      {cells.map(([c, r]) => <i key={c + "-" + r} style={{ right: c * 18, top: r * 18 }} />)}
    </div>
  );
}

export function HowItWorks() {
  return (
    <section className="band" id="how">
      <Pixels />
      <div className="wrap">
        <div className="sec-head">
          <p className="label">How it works</p>
          <h2 className="big">Three readers. One decision.<br />Every step on the record.</h2>
          <p>Each part of a post is read by a model built for it. A classifier trained on labelled tweets makes the call, and every step is timed and shown.</p>
        </div>
        <div className="flow">
          {FLOW.map(([n, title, text]) => (
            <div className="fstep" key={n}><div className="n">{n}</div><b>{title}</b><span>{text}</span></div>
          ))}
        </div>
      </div>
    </section>
  );
}

const Icon = ({ d }) => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">{d}</svg>
);

export function Features({ onTry }) {
  return (
    <div className="features">
      <div className="feat">
        <div>
          <p className="label"><Icon d={<path d="M4 12h4l3-8 4 16 3-8h2" />} />Sarcasm</p>
          <h3>Catch what the words don't mean</h3>
          <p>"I absolutely love waiting for 3 hours" reads positive word by word. An intent reader and an irony detector catch it. On 15 hand-written hard sentences the plain classifier gets 6 right and Undertone gets 13.</p>
          <a className="more" href="#workbench">Try your own →</a>
        </div>
        <div className="code">
          <div className="code-head"><span>hard sentences · click one to try it</span><b>13 / 15</b></div>
          <div className="code-body" id="tryList">
            {HARD.map(([text, label]) => (
              <button type="button" className="tryrow" key={text} onClick={() => onTry(text)}>
                <span>“{text}”</span>
                <em className={"lab " + label}>{label.toLowerCase()}</em>
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="feat">
        <div>
          <p className="label"><Icon d={<path d="M12 3v18M8 7v10M4 10v4M16 7v10M20 10v4" />} />Voice</p>
          <h3>Hear how it was said, not just what</h3>
          <p>The words go through Whisper; the sound goes through a tone model trained on 5,268 clips from 121 speakers. When cheerful words come in an angry voice, the result says so.</p>
          <a className="more" href="#workbench">Record yourself →</a>
        </div>
        <div className="code">
          <div className="code-head"><span>result.json · excerpt</span><b>real output</b></div>
          <div className="code-body">
            <div className="ln">{"{"}</div>
            <div className="ln">{"  "}<span className="tk-s">"transcript"</span>: <span className="tk-f">"I am really upset. This is terrible..."</span>,</div>
            <div className="ln">{"  "}<span className="tk-s">"voice"</span>: {"{"}</div>
            <div className="ln">{"    "}<span className="tk-s">"label"</span>: <span className="tk-f">"NEGATIVE"</span>,</div>
            <div className="ln">{"    "}<span className="tk-s">"probs"</span>: {"{ "}<span className="tk-s">"negative"</span>: 0.659, <span className="tk-s">"neutral"</span>: 0.333, <span className="tk-s">"positive"</span>: 0.008{" }"},</div>
            <div className="ln">{"    "}<span className="tk-s">"tone_conflict"</span>: <span className="tk-k">false</span></div>
            <div className="ln">{"  },"}</div>
            <div className="ln">{"  "}<span className="tk-s">"label"</span>: <span className="tk-f">"NEGATIVE"</span>, <span className="tk-s">"confidence"</span>: 0.916</div>
            <div className="ln">{"}"}</div>
          </div>
        </div>
      </div>

      <div className="feat">
        <div>
          <p className="label"><Icon d={<><circle cx="11" cy="11" r="7" /><path d="M21 21l-4.5-4.5" /></>} />Evidence</p>
          <h3>Know why it decided</h3>
          <p>Every answer comes with what each reader said, whether the signals agree, a timed run trace and a plain-language explanation. Download any result as JSON.</p>
          <a className="more" href="#accuracy">See the measurements →</a>
        </div>
        <div className="code">
          <div className="code-head"><span>signals · example</span><b>conflict flagged</b></div>
          <div className="code-body">
            <div className="ln"><span className="tk-c"># caption: "What a wonderful day, I love it!"</span></div>
            <div className="ln">{"caption      "}<span className="tk-f">positive</span></div>
            <div className="ln">{"spoken words "}<span className="tk-k">negative</span></div>
            <div className="ln">{"image        "}<span className="tk-k">negative</span></div>
            <div className="ln">{"voice tone   "}<span className="tk-k">negative</span></div>
            <div className="ln">&nbsp;</div>
            <div className="ln"><span className="tk-k">result</span> = <span className="tk-s">MIXED</span>{"   "}<span className="tk-c"># signals conflict · treat with care</span></div>
          </div>
        </div>
      </div>
    </div>
  );
}

const BEST = "v2 Text+Image fusion + LogReg";

export function Accuracy({ metrics }) {
  if (!metrics) return null;
  const names = Object.keys(metrics.rows).sort((a, b) => metrics.rows[b].accuracy_mean - metrics.rows[a].accuracy_mean);
  return (
    <section className="sec" id="accuracy">
      <div className="sec-head">
        <p className="label">Evaluation</p>
        <h2 className="big">Measured accuracy</h2>
        <p id="metricsNote">
          {metrics.n_agreeing} tweets whose text and image labels agree; mean over {metrics.n_splits} random train/test splits.
          {" "}The blue mark is what always guessing the most common label would score.
        </p>
      </div>
      <div className="card">
        <div className="chart" id="metricsChart">
          {names.map((name) => {
            const r = metrics.rows[name], best = name === BEST;
            return (
              <div className={"crow" + (best ? " best" : "")} key={name}>
                <span className="nm">{name.replace(/^v2 /, "") + (best ? "  (used)" : "")}</span>
                <div className="track">
                  <b style={{ width: r.accuracy_mean * 100 + "%" }} />
                  <u style={{ left: metrics.majority * 100 + "%" }} />
                </div>
                <span className="val">{r.accuracy_mean.toFixed(3)} ± {r.accuracy_std.toFixed(3)}</span>
              </div>
            );
          })}
        </div>
        <p className="legend"><u></u>Accuracy of always guessing the most common label</p>
      </div>
    </section>
  );
}

export function Limits() {
  return (
    <section className="sec" id="limits">
      <div className="sec-head">
        <p className="label">Honest notes</p>
        <h2 className="big">Limits</h2>
      </div>
      <div className="limits">
        {LIMITS.map(([title, text]) => <div className="lim" key={title}><b>{title}</b><span>{text}</span></div>)}
      </div>
    </section>
  );
}
