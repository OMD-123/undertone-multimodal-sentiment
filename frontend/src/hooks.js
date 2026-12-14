import { useEffect, useRef, useState } from "react";

/** "loading" | "ready" | "fail" — polls /api/health until the models are loaded */
export function useHealth() {
  const [state, setState] = useState("loading");
  useEffect(() => {
    let alive = true, timer;
    const poll = () =>
      fetch("/api/health")
        .then((r) => r.json())
        .then((h) => {
          if (!alive) return;
          if (h.error) setState("fail");
          else if (h.ready) setState("ready");
          else timer = setTimeout(poll, 1500);
        })
        .catch(() => { if (alive) timer = setTimeout(poll, 3000); });
    poll();
    return () => { alive = false; clearTimeout(timer); };
  }, []);
  return state;
}

/** measured accuracy from /api/metrics, or null until (and unless) it is available */
export function useMetrics() {
  const [m, setM] = useState(null);
  useEffect(() => {
    let alive = true;
    fetch("/api/metrics").then((r) => r.json()).then((d) => { if (alive && d.available) setM(d); }).catch(() => {});
    return () => { alive = false; };
  }, []);
  return m;
}

/** live stream summary from /api/stream: every 2 s while the section is on screen, every 15 s otherwise */
export function useStreamSummary(sectionRef) {
  const [data, setData] = useState(null);
  useEffect(() => {
    let alive = true, timer, visible = false, io;
    const poll = () =>
      fetch("/api/stream")
        .then((r) => r.json())
        .then((d) => { if (alive) setData(d); })
        .catch(() => {})
        .finally(() => {
          if (!alive) return;
          clearTimeout(timer);
          timer = setTimeout(poll, visible ? 2000 : 15000);
        });
    if ("IntersectionObserver" in window && sectionRef.current) {
      io = new IntersectionObserver((e) => { visible = e[0].isIntersecting; if (visible) poll(); }, { threshold: 0.1 });
      io.observe(sectionRef.current);
    }
    poll();
    return () => { alive = false; clearTimeout(timer); if (io) io.disconnect(); };
  }, [sectionRef]);
  return data;
}

/** a temporary URL for a File or Blob, released when it changes or the component goes away */
export function useObjectUrl(blob) {
  const [url, setUrl] = useState(null);
  useEffect(() => {
    if (!blob) { setUrl(null); return; }
    const u = URL.createObjectURL(blob);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [blob]);
  return url;
}

/** microphone recording, up to 30 seconds; calls onAudio(File) when it stops */
export function useRecorder(onAudio, onError) {
  const [on, setOn] = useState(false);
  const [label, setLabel] = useState("Record voice");
  const [hint, setHint] = useState("");
  const recRef = useRef(null);
  const cbRef = useRef({ onAudio, onError });
  cbRef.current = { onAudio, onError };

  useEffect(() => () => {
    const rec = recRef.current;
    if (rec && rec.state === "recording") rec.stop();
  }, []);

  async function toggle() {
    const cur = recRef.current;
    if (cur && cur.state === "recording") { cur.stop(); return; }
    if (!navigator.mediaDevices || !window.MediaRecorder) { cbRef.current.onError("Recording is not supported in this browser."); return; }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
    catch (e) { cbRef.current.onError("Microphone not available: " + (e.message || e.name)); return; }
    cbRef.current.onError("");
    const chunks = [];
    const type = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported(t));
    const rec = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
    recRef.current = rec;
    const start = Date.now();
    let timer;
    rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    rec.onstop = () => {
      clearInterval(timer);
      stream.getTracks().forEach((t) => t.stop());
      const took = Math.round((Date.now() - start) / 1000);
      const mt = (rec.mimeType || "audio/webm").split(";")[0];
      const ext = mt.includes("ogg") ? "ogg" : mt.includes("mp4") ? "m4a" : "webm";
      cbRef.current.onAudio(new File([new Blob(chunks, { type: mt })], "recording." + ext, { type: mt }));
      setOn(false);
      setLabel("Record again");
      setHint("Recorded " + took + " s. It is in the Audio card below.");
    };
    rec.start();
    setOn(true);
    setLabel("Stop 0:00");
    timer = setInterval(() => {
      const t = Math.floor((Date.now() - start) / 1000);
      setLabel("Stop 0:" + String(t).padStart(2, "0"));
      if (t >= 30 && rec.state === "recording") rec.stop();
    }, 250);
  }

  return { on, label, hint, toggle };
}
