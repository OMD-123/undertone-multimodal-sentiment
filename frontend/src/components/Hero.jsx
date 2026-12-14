import { useEffect, useRef, useState } from "react";
import { HERO, DEMO_MS } from "../data.js";
import { labelText, runningStates, secs, sleep, traceStates } from "../lib.js";

const reduced = typeof window !== "undefined" && window.matchMedia
  && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const DEMO_DONE = Object.fromEntries(HERO.map(([step]) => [step, { state: "done", text: "completed | " + secs(DEMO_MS[step]) }]));
const DEMO_NOTE = "# example run · completed in 2.9s";
const DEMO_RET = "# negative · confidence 0.62";

/**
 * The faint code panel on the right of the first screen.
 * run.mode: "demo" loops an example run; "running" / "done" / "failed" show your own post,
 * and 20 seconds after it finishes the example loop comes back (onIdle).
 */
function HeroCode({ run, onIdle }) {
  const [steps, setSteps] = useState({});
  const [note, setNote] = useState("# example run");
  const [ret, setRet] = useState("");
  const idleRef = useRef(onIdle);
  idleRef.current = onIdle;

  useEffect(() => {
    if (run.mode === "demo") {
      if (reduced) { setSteps(DEMO_DONE); setNote(DEMO_NOTE); setRet(DEMO_RET); return; }
      let alive = true;
      const set = (step, state, text) => setSteps((s) => ({ ...s, [step]: { state, text } }));
      (async () => {
        while (alive) {
          setSteps({});
          setNote("# example run · sarcastic caption + photo + voice");
          setRet("");
          await sleep(1100);
          for (const [step] of HERO) {
            if (!alive) return;
            set(step, "run", "running");
            await sleep(step === "check-intent" ? 1500 : 850);
            if (!alive) return;
            set(step, "done", "completed | " + secs(DEMO_MS[step]));
          }
          setNote(DEMO_NOTE);
          setRet(DEMO_RET);
          await sleep(4200);
        }
      })();
      return () => { alive = false; };
    }
    if (run.mode === "running") {
      setSteps(runningStates(run.has));
      setNote("# your post · running");
      setRet("");
      return;
    }
    if (run.mode === "done") {
      const r = run.result;
      setSteps(traceStates(r.trace));
      setNote("# your post · completed in " + r.latency_s + "s");
      setRet("# " + labelText(r.label.toLowerCase()) + " · confidence " + r.confidence.toFixed(2));
    } else {
      setNote("# your post · failed");
      setRet("");
    }
    const t = setTimeout(() => idleRef.current(), 20000);
    return () => clearTimeout(t);
  }, [run]);

  return (
    <div className="hcode" aria-label="Animated run of the Undertone pipeline">
      <div className="ln"><span className="tk-k">from</span> undertone <span className="tk-k">import</span> <span className="tk-g">step</span></div>
      <div className="ln"><span className="tk-k">from</span> models <span className="tk-k">import</span> <span className="tk-g">whisper, roberta, clip, wav2vec2</span></div>
      <div className="ln">&nbsp;</div>
      <div className="ln"><span className="tk-k">def</span> <span className="tk-fn">analyse</span>(post):</div>
      <div className="ln">{"    "}<span className="tk-c"># caption, image and audio: any mix</span></div>
      <div id="heroSteps">
        {HERO.map(([step, variable, model, args]) => {
          const s = steps[step] || { state: "", text: "" };
          return (
            <div key={step} className={"hblk " + s.state} data-step={step}>
              <span className="hp">{s.text}</span>
              <div className="hbody">
                <div className="ln">
                  {"    "}<span className="tk-v">{variable}</span> = <span className="tk-k">step</span>(
                  <span className="tk-s">"{step}"</span>,
                </div>
                <div className="ln">{"        "}<span className="tk-fn">{model}</span>{args})</div>
              </div>
            </div>
          );
        })}
      </div>
      <div className="ln">{"    "}<span className="tk-k">return</span> label, why{"  "}<span className="tk-c" id="heroLabel">{ret}</span></div>
      <div className="ln tk-c" id="heroNote" style={{ marginTop: 8 }}>{note}</div>
    </div>
  );
}

export default function Hero({ run, onIdle }) {
  const [copied, setCopied] = useState(false);
  function copy() {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText("python app.py").then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    }).catch(() => {});
  }
  return (
    <div className="hero-wrap" id="top">
      <div className="wrap">
        <header className="hero">
          <div className="hero-left">
            <p className="label">Multimodal sentiment · social media</p>
            <h1>Read the feeling<br />under every<br /><span className="outline">post.</span></h1>
            <p className="lede">
              Undertone reads the caption, the picture and the tone of voice of a social media post together.
              It catches sarcasm and mixed feelings, and shows the evidence behind every answer.
            </p>
            <div className="cta">
              <a className="btn" href="#workbench">Analyse a post</a>
              <button type="button" className="btn ghost" id="copyCmd" title="Copy the start command" onClick={copy}>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <rect x="9" y="9" width="12" height="12" rx="2" /><path d="M5 15V5a2 2 0 0 1 2-2h10" />
                </svg>
                <span>{copied ? "copied" : "python app.py"}</span>
              </button>
            </div>
          </div>
          <HeroCode run={run} onIdle={onIdle} />
        </header>
      </div>
    </div>
  );
}
