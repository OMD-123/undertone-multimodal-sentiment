import { useEffect, useImperativeHandle, useRef, useState } from "react";
import { EXAMPLES, EXAMPLE_OPTIONS } from "../data.js";
import { kindOf, size } from "../lib.js";
import { useObjectUrl, useRecorder } from "../hooks.js";
import ResultCard from "./Result.jsx";

const ACCEPT = "image/*,audio/*,video/*,.heic,.heif,.avif,.tif,.tiff,.jfif,.webp,.m4a,.aac,.opus,.webm,.mp4,.ogg,.flac";
const FORMATS = "Images: JPG, PNG, WebP, GIF, TIFF, HEIC, AVIF · Audio: WAV, MP3, FLAC, OGG, M4A, Opus";

async function fetchSample(name) {
  if (!name) return null;
  const blob = await (await fetch("/samples/" + name)).blob();
  return new File([blob], name, { type: blob.type });
}

function postTitle(post) {
  const parts = [];
  if (post.text.trim()) parts.push("“" + post.text.trim().slice(0, 60) + "”");
  if (post.image) parts.push("image");
  if (post.audio) parts.push("audio");
  return parts.join(" + ") || "post";
}

/** Image or Audio card under the drop zone: preview, file name and size, Remove */
function Slot({ kind, file, onRemove }) {
  const url = useObjectUrl(file);
  const [broken, setBroken] = useState(false);
  useEffect(() => setBroken(false), [file]);
  const isImage = kind === "image";
  return (
    <div className="slot">
      <div className="slot-h">
        <span>{isImage ? "Image" : "Audio"}</span>
        {file && <button type="button" className="x" id={isImage ? "rmImage" : "rmAudio"} onClick={onRemove}>Remove</button>}
      </div>
      <div className="slot-b" id={kind + "Preview"}>
        {!file && <p className="none">{isImage ? "No image" : "No audio"}</p>}
        {file && isImage && (broken
          ? <p className="none">No preview in this browser; the server can still read it</p>
          : url && <img src={url} alt={file.name} onError={() => setBroken(true)} />)}
        {file && !isImage && url && <audio src={url} controls />}
        {file && <p className="fname">{file.name} · {size(file.size)}</p>}
      </div>
    </div>
  );
}

/**
 * The workbench: the post form on the left and the result card on the right.
 * onRun tells the hero panel what is happening ({mode: "running" | "done" | "failed"}).
 * apiRef.current.tryText(text) analyses a caption on its own (used by the hard-sentence list).
 */
export default function Workbench({ apiRef, onRun }) {
  const [text, setText] = useState("");
  const [example, setExample] = useState("");
  const [image, setImage] = useState(null);
  const [audio, setAudio] = useState(null);
  const [llm, setLlm] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [view, setView] = useState({ kind: "empty" });
  const [history, setHistory] = useState([]);
  const [tab, setTab] = useState("summary");

  const formRef = useRef(null);
  const pickerRef = useRef(null);
  const busyRef = useRef(false);
  const latest = useRef({});
  latest.current = { llm, onRun };
  const recorder = useRecorder(setAudio, setError);

  function takeFiles(list) {
    const bad = [];
    for (const f of list) {
      const k = kindOf(f);
      if (k === "image") setImage(f);
      else if (k === "audio") setAudio(f);
      else bad.push(f.name);
    }
    setError(bad.length ? "Not an image or audio file: " + bad.join(", ") : "");
  }
  latest.current.takeFiles = takeFiles;

  // drag and drop anywhere on the page, paste from the clipboard, Ctrl+Enter to analyse
  useEffect(() => {
    let depth = 0;
    const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
    const enter = (e) => { if (hasFiles(e)) { depth++; setDragging(true); } };
    const leave = () => { depth = Math.max(0, depth - 1); if (!depth) setDragging(false); };
    const over = (e) => { if (hasFiles(e)) e.preventDefault(); };
    const drop = (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth = 0;
      setDragging(false);
      latest.current.takeFiles(e.dataTransfer.files);
    };
    const paste = (e) => {
      const files = e.clipboardData && e.clipboardData.files;
      if (files && files.length) { e.preventDefault(); latest.current.takeFiles(files); }
    };
    const key = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !busyRef.current) { e.preventDefault(); formRef.current.requestSubmit(); }
    };
    const events = [["dragenter", enter], ["dragleave", leave], ["dragover", over], ["drop", drop], ["paste", paste], ["keydown", key]];
    events.forEach(([n, f]) => document.addEventListener(n, f));
    return () => events.forEach(([n, f]) => document.removeEventListener(n, f));
  }, []);

  useEffect(() => { document.body.classList.toggle("dragging", dragging); }, [dragging]);

  async function analyse(post) {
    if (busyRef.current) return;
    const has = { text: !!post.text.trim(), image: !!post.image, audio: !!post.audio };
    const fd = new FormData();
    fd.append("text", post.text);
    if (post.image) fd.append("image", post.image);
    if (post.audio) fd.append("audio", post.audio);
    fd.append("explain", latest.current.llm ? "llm" : "template");
    busyRef.current = true;
    setBusy(true);
    setView({ kind: "loading", has, t0: Date.now() });
    latest.current.onRun({ mode: "running", has });
    try {
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        setView({ kind: "error", message: data.error || "Request failed" });
        latest.current.onRun({ mode: "failed" });
      } else {
        const when = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        setHistory((h) => [{ id: Date.now(), r: data, title: postTitle(post), when }, ...h].slice(0, 8));
        setView({ kind: "result", r: data });
        latest.current.onRun({ mode: "done", result: data });
      }
    } catch (err) {
      setView({ kind: "error", message: "Could not reach the server: " + err.message });
      latest.current.onRun({ mode: "failed" });
    }
    busyRef.current = false;
    setBusy(false);
  }

  async function loadExample(i) {
    const ex = EXAMPLES[i];
    setExample(String(i));
    setText(ex.text);
    setError("");
    const [img, aud] = await Promise.all([fetchSample(ex.image), fetchSample(ex.audio)]);
    setImage(img);
    setAudio(aud);
    return { text: ex.text, image: img, audio: aud };
  }

  useImperativeHandle(apiRef, () => ({
    tryText(t) {
      setText(t);
      setExample("");
      setImage(null);
      setAudio(null);
      document.getElementById("workbench").scrollIntoView({ behavior: "smooth" });
      setTimeout(() => analyse({ text: t, image: null, audio: null }), 350);
    },
  }));

  function clear() {
    setText("");
    setExample("");
    setError("");
    setImage(null);
    setAudio(null);
    setView({ kind: "empty" });
  }

  function openHistory(r) {
    setView({ kind: "result", r });
    latest.current.onRun({ mode: "done", result: r });
    document.getElementById("result").scrollIntoView({ behavior: "smooth" });
  }

  function onSubmit(e) {
    e.preventDefault();
    analyse({ text, image, audio });
  }

  const browse = () => pickerRef.current.click();

  return (
    <section className="sec" id="workbench">
      <div className="sec-head">
        <p className="label">Workbench</p>
        <h2 className="big">Analyse a post</h2>
        <p>Write a caption, drop in a picture or a voice clip, or record yourself. Any combination works.</p>
      </div>
      <div className="bench">
        <form className="card" id="form" autoComplete="off" ref={formRef} onSubmit={onSubmit}>
          <h3>
            <span>Post</span>
            <select id="example" aria-label="Load an example post" value={example}
              onChange={(e) => { if (e.target.value !== "") loadExample(+e.target.value); else setExample(""); }}>
              <option value="">Choose an example (optional)</option>
              {EXAMPLE_OPTIONS.map((name, i) => <option key={i} value={i}>{name}</option>)}
            </select>
          </h3>
          <label className="field">
            <span>Caption</span>
            <textarea id="text" value={text} onChange={(e) => setText(e.target.value)}
              placeholder="Text of the post, tweet or comment  (Ctrl+Enter to analyse)" />
          </label>
          <div className="field">
            <span>Image and audio</span>
            <div className="drop-row">
              <div className={"drop" + (dragging ? " over" : "")} id="drop" tabIndex={0} role="button"
                aria-label="Drop an image or audio file, or press Enter to browse" title={FORMATS}
                onClick={browse}
                onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); browse(); } }}>
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
                  <path d="M12 15V3m0 12l-4.5-4.5M12 15l4.5-4.5" /><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" />
                </svg>
                <b>Drop an image or audio file</b>
                <span>or click to browse · Ctrl+V to paste</span>
              </div>
              <button type="button" className={"plain rec" + (recorder.on ? " on" : "")} id="rec"
                title="Record up to 30 seconds from your microphone" onClick={recorder.toggle}>
                <i></i><span>{recorder.label}</span>
              </button>
            </div>
            <p className="hint rec-hint" id="recHint">{recorder.hint}</p>
            <input type="file" id="picker" ref={pickerRef} multiple hidden accept={ACCEPT}
              onChange={(e) => { takeFiles(e.target.files); e.target.value = ""; }} />
            <p className="drop-err" id="dropErr" hidden={!error}>{error}</p>
            <div className="slots">
              <Slot kind="image" file={image} onRemove={() => setImage(null)} />
              <Slot kind="audio" file={audio} onRemove={() => setAudio(null)} />
            </div>
          </div>
          <label className="check field">
            <input type="checkbox" id="llm" checked={llm} onChange={(e) => setLlm(e.target.checked)} />
            <div>Explain with a language model (slower)</div>
          </label>
          <div className="row">
            <button type="submit" id="go" disabled={busy}>{busy ? "Analysing…" : "Analyse"}</button>
            <button type="button" className="plain" id="clear" onClick={clear}>Clear</button>
          </div>
        </form>

        <ResultCard view={view} history={history} tab={tab} onTab={setTab}
          onQuick={async (i) => analyse(await loadExample(i))} onOpenHistory={openHistory} />
      </div>
    </section>
  );
}
