// Fixed content used across the page.

export const EXAMPLES = [
  { text: "What a beautiful sunny day, I am so happy!", image: "happy.png", audio: "speech_positive.wav" },
  { text: "This is awful, I am furious about it.", image: "sad.png", audio: "speech_negative.wav" },
  { text: "Oh great, another delay. Just what I needed. Wonderful.", image: "sad.png", audio: "speech_sarcastic.wav" },
  { text: "Best day ever, living the dream!", image: "sad.png", audio: null },
  { text: "I love this phone, the battery lasts forever.", image: null, audio: null },
];

export const EXAMPLE_OPTIONS = [
  "Positive: caption, image and speech agree",
  "Negative: caption, image and speech agree",
  "Sarcastic words spoken over a gloomy image",
  "Cheerful caption on a gloomy image",
  "Caption only",
];

// one-click examples shown in the empty result card: [example index, title, description]
export const QUICK = [
  [2, "Sarcasm", "Sarcastic words, gloomy photo and a voice clip"],
  [3, "Misleading caption", "A cheerful caption on a gloomy photo"],
  [0, "Everything agrees", "Happy caption, sunny photo, happy voice"],
  [4, "Caption only", "Just the text of a post"],
];

export const HARD = [
  ["I absolutely love waiting for 3 hours.", "NEGATIVE"],
  ["Wow, what a genius decision!", "NEGATIVE"],
  ["Thanks for nothing!", "NEGATIVE"],
  ["Not bad, actually.", "POSITIVE"],
  ["I could not be happier with the service.", "POSITIVE"],
  ["The food wasn't terrible, but wasn't amazing either.", "NEUTRAL"],
];

// pipeline steps: [step name, variable, model, input] — the names match `trace` in the API result
export const STEPS = [
  ["transcribe-speech", "words", "whisper", "post.audio"],
  ["read-words", "text", "roberta", "caption + words"],
  ["read-image", "image", "clip", "post.image"],
  ["listen-to-tone", "tone", "wav2vec2", "post.audio"],
  ["check-intent", "intent", "judge", "text"],
  ["decide", "label", "classifier", "text, image, tone"],
  ["explain", "why", "explain", "label"],
];

export const HERO = [
  ["transcribe-speech", "words", "whisper", "(post.audio)"],
  ["read-words", "text", "roberta", "(post.caption + words)"],
  ["read-image", "image", "clip", "(post.image)"],
  ["listen-to-tone", "tone", "wav2vec2", "(post.audio)"],
  ["check-intent", "intent", "judge", "(text)"],
  ["decide", "label", "classifier", "(text, image, tone, intent)"],
  ["explain", "why", "explain", "(label)"],
];

// timings measured on a real run: "Oh great, another delay." + gloomy photo + voice clip
export const DEMO_MS = {
  "transcribe-speech": 834, "read-words": 137, "read-image": 118, "listen-to-tone": 256,
  "check-intent": 1600, "decide": 1, "explain": 1,
};

export const TABS = [
  ["summary", "Summary"], ["readers", "Readers"], ["checks", "Checks"], ["trace", "Trace"], ["raw", "Raw"],
];

export const LIMITS = [
  ["Separate training data", "Text and image are trained on MVSA-Single (about 4,900 English tweets); voice tone on 5,268 acted speech clips from 121 speakers. No dataset has all three together, so the three-way combination has not been measured as a whole. Voice enters at a fixed weight of 0.15, and only when real speech is detected."],
  ["Accuracy ceiling", "0.83 for negative / neutral / positive, the same with end-to-end fine-tuning; 0.895 for positive vs negative only. Most errors involve neutral tweets, and the MVSA labels themselves are noisy."],
  ["Voice tone", "0.76 accuracy on speakers it never heard, but weak on new recording setups. Acted emotion is easier than real conversation, and synthetic voices (such as the demo samples) are often misread as negative."],
  ["Sarcasm and mixed", "13 of 15 hand-written hard sentences are correct, with thresholds chosen on small samples. The mixed label rarely fires, and the caption-versus-image sarcasm cue is only partly validated."],
  ["Conflicting signals", "When caption, image and voice disagree, the words decide and the confidence can be higher than it should be. The \"signals conflict\" badge marks these posts."],
  ["Language and speed", "English only. Runs on CPU: text and image take about a second, posts with speech 10 to 30 seconds."],
];

export const FLOW = [
  ["01 · READ", "Words, picture, voice", "Whisper transcribes speech and adds it to the caption. A tweet-trained RoBERTa reads the words, CLIP reads the image, wav2vec2 listens to the tone."],
  ["02 · DECIDE", "Trained on real tweets", "A classifier trained on 2,592 labelled MVSA tweets combines words and image. Voice tone nudges the result at a small fixed weight."],
  ["03 · CHECK", "Look for the catch", "A second reader looks for sarcasm, negation and mixed opinions. An irony detector reverses wording that is very likely ironic."],
  ["04 · EXPLAIN", "Show the evidence", "Each reader's view, the run trace and a plain-language explanation. The explanation cannot change the label."],
];
