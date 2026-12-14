import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { QUICK, TABS } from "../data.js";
import { fmt, labelText, runningStates, tone, traceStates } from "../lib.js";
import { useObjectUrl } from "../hooks.js";
import RunSteps from "./RunSteps.jsx";

function Section({ title, children }) {
  return <div className="sect"><p className="label">{title}</p>{children}</div>;
}

function BarGrid({ probs, keys }) {
  return (
    <div className="bars">
      {keys.filter((k) => probs[k] !== undefined).map((k) => (
        <Fragment key={k}>
          <span>{k}</span>
          <div className="bar"><b className={k} style={{ width: probs[k] * 100 + "%" }} /></div>
          <span className="meta">{probs[k].toFixed(2)}</span>
        </Fragment>
      ))}
    </div>
  );
}

/** negative → positive gradient with a marker at the post's valence */
function Meter({ valence }) {
  const left = Math.max(0, Math.min(100, ((valence + 1) / 2) * 100));
  return (
    <div className="meter">
      <div className="mtrack"><i className="mmark" style={{ left: left + "%" }} title={"valence " + fmt(valence)} /></div>
      <div className="mlabels"><span>negative</span><span>neutral</span><span>positive</span></div>
    </div>
  );
}

function signalsOf(r) {
  const sig = [], mm = r.modalities || {};
  if (mm.text && mm.text.confidence > 0) sig.push(["Caption", tone(mm.text.valence)]);
  if (mm.audio && mm.audio.confidence > 0) sig.push(["Spoken words", tone(mm.audio.valence)]);
  if (mm.image && mm.image.confidence > 0) sig.push(["Image", tone(mm.image.valence)]);
  if (r.voice) sig.push(["Voice tone", r.voice.label.toLowerCase()]);
  return sig;
}

function Signals({ r }) {
  const sig = signalsOf(r);
  if (!sig.length) return null;
  const pol = sig.map((x) => x[1]);
  const conflict = pol.includes("positive") && pol.includes("negative");
  return (
    <div className="signals">
      {sig.map(([name, t]) => <span key={name} className={"sig " + t}><i></i>{name}: {t}</span>)}
      {sig.length > 1 && (
        <span className={"badge " + (conflict ? "warn" : "ok")}>{conflict ? "Signals conflict · treat with care" : "Signals agree"}</span>
      )}
    </div>
  );
}

const has = (x) => x !== null && x !== undefined;
const READER_NAMES = { text: "caption", audio: "spoken words", image: "image" };

function SummaryTab({ r }) {
  return (
    <>
      {r.learned_probs && (
        <Section title="Class probabilities"><BarGrid probs={r.learned_probs} keys={["negative", "neutral", "positive", "mixed"]} /></Section>
      )}
      <Section title="Explanation">
        <div className="why">
          {r.explanation.explanation}
          <small>{r.explanation.source === "llm" ? "Written by a language model from the facts above" : "Fixed template from the facts above"}</small>
        </div>
      </Section>
    </>
  );
}

function ReadersTab({ r }) {
  const mm = r.modalities || {};
  const mods = Object.keys(mm);
  return (
    <>
      {mods.length > 0 && (
        <Section title="What each reader said">
          <table>
            <thead><tr><th>Reader</th><th>Reading</th><th>Valence</th><th>Confidence</th></tr></thead>
            <tbody>
              {mods.map((m) => {
                const d = mm[m], used = d.confidence > 0;
                return (
                  <tr key={m}>
                    <td>{READER_NAMES[m] || m}</td>
                    <td><span className={"chip " + (used ? tone(d.valence) : "none")}>{used ? labelText(d.label.toLowerCase()) : "no usable signal"}</span></td>
                    <td className="num">{used ? fmt(d.valence) : "—"}</td>
                    <td className="num">{used ? d.confidence.toFixed(2) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Section>
      )}
      {r.audio_transcript && <Section title="Speech transcript"><div className="quote">“{r.audio_transcript}”</div></Section>}
      {r.voice && (
        <Section title="Voice tone (how it sounds, not what is said)">
          <BarGrid probs={r.voice.probs} keys={["negative", "neutral", "positive"]} />
          {r.voice.tone_conflict && <p className="hint">The words and the tone of voice disagree.</p>}
        </Section>
      )}
    </>
  );
}

function ChecksTab({ r }) {
  const rows = [["Modality disagreement", r.incongruence.toFixed(2) + "  (0 agree, 1 conflict)"], ["Sarcasm cue", r.sarcasm_likely ? "yes" : "no"]];
  if (has(r.irony_probability)) rows.push(["Irony detector", r.irony_probability.toFixed(2) + (r.irony_reversed ? "  (positive reading reversed)" : "")]);
  if (has(r.text_image_alignment)) rows.push(["Caption / image match", r.text_image_alignment.toFixed(2)]);
  if (has(r.arousal)) rows.push(["Vocal intensity", r.arousal.toFixed(2)]);
  if (r.rule_based_label) rows.push(["Rule-based label", r.rule_based_label.toLowerCase()]);
  return (
    <>
      <Section title="Sarcasm and disagreement checks">
        <dl className="kv">{rows.map(([k, v]) => <Fragment key={k}><dt>{k}</dt><dd>{v}</dd></Fragment>)}</dl>
      </Section>
      {r.notes && r.notes.length > 0 && (
        <Section title="Notes"><ul className="notes">{r.notes.map((n, i) => <li key={i}>{n}</li>)}</ul></Section>
      )}
      {r.errors && (
        <Section title="Problems">{Object.keys(r.errors).map((k) => <div className="err" key={k}>{k}: {r.errors[k]}</div>)}</Section>
      )}
    </>
  );
}

function TraceTab({ r }) {
  if (!r.trace) return null;
  return (
    <Section title={"Run trace · " + r.latency_s + " s in total"}>
      <div className="code-body" style={{ padding: 0 }}><RunSteps states={traceStates(r.trace)} /></div>
    </Section>
  );
}

function RawTab({ json }) {
  return <Section title="Full result"><pre className="raw">{json}</pre></Section>;
}

function ResultView({ r, tab, onTab }) {
  const json = useMemo(() => JSON.stringify(r, null, 2), [r]);
  const blob = useMemo(() => new Blob([json], { type: "application/json" }), [json]);
  const href = useObjectUrl(blob);
  const current = TABS.some(([k]) => k === tab) ? tab : "summary";
  const panels = {
    summary: <SummaryTab r={r} />, readers: <ReadersTab r={r} />, checks: <ChecksTab r={r} />,
    trace: <TraceTab r={r} />, raw: <RawTab json={json} />,
  };
  return (
    <>
      <div className="verdict">
        <span className={"word " + r.label}>{labelText(r.label)}</span>
        <div className="pills">
          <span className="pill">confidence {r.confidence.toFixed(2)}</span>
          <span className="pill">{r.fusion === "learned" ? "trained classifier" : "rule-based"}</span>
          <span className="pill ready">completed | {r.latency_s}s</span>
        </div>
      </div>
      <Meter valence={r.valence} />
      <Signals r={r} />
      <div className="tabs" role="tablist">
        {TABS.map(([k, name]) => (
          <button type="button" key={k} className="tab" role="tab" data-tab={k} aria-selected={k === current} onClick={() => onTab(k)}>{name}</button>
        ))}
      </div>
      {TABS.map(([k]) => <div className="tabpanel" role="tabpanel" key={k} hidden={k !== current}>{panels[k]}</div>)}
      <div className="foot">
        {href && <a className="dl" href={href} download="undertone-result.json">Download result (JSON)</a>}
        <span className="hint">Ctrl+Enter analyses the current post</span>
      </div>
    </>
  );
}

function Loading({ has: parts, t0 }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  const steps = ["reading the words"];
  if (parts.image) steps.push("looking at the image");
  if (parts.audio) steps.push("transcribing and listening to the voice");
  steps.push("checking for sarcasm");
  return (
    <div className="loading">
      <div className="bar2"><b /></div>
      <p>
        <b>{Math.floor((now - t0) / 1000)} s</b>
        {"  ·  " + steps.join(", ") + (parts.audio ? "  (posts with speech take 10 to 30 s)" : "")}
      </p>
      <RunSteps states={runningStates(parts)} style={{ marginTop: 18 }} />
    </div>
  );
}

function Empty({ onQuick }) {
  return (
    <div className="empty2">
      <p className="lead">Add a caption, a picture or a voice clip on the left, or try one of these:</p>
      <div className="quick">
        {QUICK.map(([i, title, text]) => (
          <button type="button" className="qbtn" key={i} onClick={() => onQuick(i)}><b>{title}</b><span>{text}</span></button>
        ))}
      </div>
    </div>
  );
}

function History({ items, onOpen }) {
  if (items.length < 2) return null;
  return (
    <Section title="Recent results (click to view)">
      <div className="hist-list">
        {items.map((h) => (
          <button type="button" className="hist" key={h.id} onClick={() => onOpen(h.r)}>
            <span className={"lab " + h.r.label}>{labelText(h.r.label)}</span>
            <span className="t">{h.title}</span>
            <span className="w">{h.when}</span>
          </button>
        ))}
      </div>
    </Section>
  );
}

/**
 * Right-hand card of the workbench.
 * view.kind: "empty" (one-click examples), "loading" (live trace), "result" or "error".
 */
export default function ResultCard({ view, history, tab, onTab, onQuick, onOpenHistory }) {
  const ref = useRef(null);
  useEffect(() => { if (ref.current) ref.current.scrollTop = 0; }, [view]);
  const showHistory = view.kind === "empty" || view.kind === "result";
  return (
    <div className="card" id="result" ref={ref}>
      <h3>Result</h3>
      {view.kind === "empty" && <Empty onQuick={onQuick} />}
      {view.kind === "loading" && <Loading has={view.has} t0={view.t0} />}
      {view.kind === "error" && <div className="err">{view.message}</div>}
      {view.kind === "result" && <ResultView r={view.r} tab={tab} onTab={onTab} />}
      {showHistory && <History items={history} onOpen={onOpenHistory} />}
    </div>
  );
}
