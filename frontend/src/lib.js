// Small formatting and file helpers.

export const fmt = (x) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(2);
export const tone = (v) => (v > 0.25 ? "positive" : v < -0.25 ? "negative" : "neutral");
export const pct = (x) => (x * 100).toFixed(1) + "%";
export const secs = (ms) => (ms >= 1000 ? (ms / 1000).toFixed(1) + "s" : Math.max(ms, 1) + "ms");
export const size = (n) => (n > 1048576 ? (n / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(n / 1024)) + " KB");
export const labelText = (label) => label.replace("_", " ");

const IMG_EXT = /\.(png|jpe?g|jfif|gif|bmp|webp|tiff?|heic|heif|avif|ico)$/i;
const AUD_EXT = /\.(wav|mp3|m4a|aac|ogg|oga|opus|flac|webm|mp4|wma|aiff?)$/i;

/** "image", "audio" or null for anything else */
export function kindOf(f) {
  if (f.type.startsWith("image/") || IMG_EXT.test(f.name)) return "image";
  if (f.type.startsWith("audio/") || f.type.startsWith("video/") || AUD_EXT.test(f.name)) return "audio";
  return null;
}

/** which pipeline steps will run for a post with these parts */
export function willRun(has) {
  return {
    "transcribe-speech": has.audio,
    "read-words": has.text || has.audio,
    "read-image": has.image,
    "listen-to-tone": has.audio,
    "check-intent": has.text || has.audio,
    "decide": true,
    "explain": true,
  };
}

/** step states while a post is running: { step: { state, text } } */
export function runningStates(has) {
  const will = willRun(has), out = {};
  for (const step in will) out[step] = will[step] ? { state: "run", text: "running" } : { state: "skip", text: "skipped" };
  return out;
}

/** step states from a finished result's trace */
export function traceStates(trace) {
  const out = {};
  for (const t of trace || []) {
    out[t.step] = t.status === "completed"
      ? { state: "done", text: "completed | " + secs(t.ms) }
      : { state: "skip", text: t.note || "skipped" };
  }
  return out;
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
