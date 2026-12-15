# Undertone

**Read the feeling under every post.** Multimodal sentiment analysis for social media:
Undertone reads a post's **caption, image and voice** together and returns one sentiment
(positive, neutral, negative or mixed) with the evidence behind it. It catches sarcasm,
flags posts whose signals conflict, and processes a live stream of posts on a Dask cluster
into a Parquet data lake.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![Flask](https://img.shields.io/badge/Flask-API-000000?logo=flask&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Dask](https://img.shields.io/badge/Dask-streaming-FC6E6B)
![DuckDB](https://img.shields.io/badge/DuckDB-Parquet-FFF000?logo=duckdb&logoColor=black)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<p align="center">
  <img src="web/media/demo.gif" width="800" alt="Undertone demo: a sarcastic caption is typed, a gloomy photo and a voice clip are dropped in, and the result shows NEGATIVE with the conflicting signals and a timed run trace">
</p>
<p align="center">
  <sub>Recorded from the running app, played 1.6× faster. A sarcastic caption, a gloomy photo and a voice clip go in;
  the verdict, the conflicting signals and a timed run trace come out. <a href="web/media/demo.mp4">MP4 version</a></sub>
</p>

## Contents

- [Highlights](#highlights)
- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Share it with a public link](#share-it-with-a-public-link)
- [Using the web app](#using-the-web-app)
- [REST API](#rest-api)
- [Command line](#command-line)
- [Tests](#tests)
- [Reproduce the training](#reproduce-the-training)
- [Results](#results)
- [Big data: streaming layer](#big-data-streaming-layer)
- [Frontend development (React)](#frontend-development-react)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Highlights

All numbers are measured on held-out data that the models were not trained on.

| Measure | Result | Data |
|---|---|---|
| Three-way accuracy (negative / neutral / positive) | **82.7%** | MVSA-Single tweets, text + image, 5 random splits |
| Positive vs negative | **89.5%** | same tweets, neutral left out |
| Voice tone on speakers never heard in training | **76.3%** | 5,268 speech clips, 121 speakers |
| Hard sentences (sarcasm, negation, mixed) | **13 / 15** | the trained classifier alone gets 6 / 15 |
| Calm, neutral faces recognised as neutral | **67.6%** (was 6.8%) | 2,287 AffectNet face photos |
| Stream throughput on one laptop worker | **1.14 posts/s** | 270 posts, 0 errors |

## Features

- **Any mix of inputs.** Caption only, image only, voice only, or all three together.
- **Trained decision maker.** A classifier trained on 2,592 labelled tweets combines the
  readings of the words and the image.
- **Sarcasm and irony.** An intent reader (a small language model) and an irony detector
  catch posts like "I absolutely love waiting for 3 hours."
- **Voice tone.** Whisper turns speech into text; a separate tone model listens to how it
  was said and flags cheerful words spoken in an angry voice.
- **Evidence for every answer.** What each reader said, whether the signals agree, a
  timed trace of every step, a plain-language explanation and the full JSON.
- **Many file formats.** Images: JPG, PNG, WebP, GIF, BMP, TIFF, HEIC, AVIF.
  Audio: WAV, MP3, FLAC, OGG, M4A, AAC, Opus, WebM.
- **Web app.** Drag and drop, paste from the clipboard, record from the microphone,
  one-click examples, result tabs and history.
- **Big data streaming.** A replayed stream of posts runs through a Dask cluster into a
  Parquet lake partitioned by date and hour, queried live with DuckDB. Python only, no Java.
- **Runs locally on a CPU.** Uploaded files are processed in memory and deleted after
  each request.

## How it works

```mermaid
flowchart LR
    C[Caption] --> T
    A[Speech clip] --> W[Whisper<br/>speech to text] --> T[Words<br/>tweet-RoBERTa, SST-2, CLIP text]
    I[Image] --> V[Picture<br/>CLIP image]
    A --> P[Voice tone<br/>wav2vec2 + trained head]
    T --> D{Trained<br/>classifier}
    V --> D
    D --> J[Intent check<br/>LLM judge + irony detector]
    J --> M[Combine<br/>voice tone at weight 0.15]
    P --> M
    M --> L[Label + confidence]
    L --> E[Checks, run trace<br/>and explanation]
```

1. **Read each part with pretrained models.** Tweet-RoBERTa, DistilBERT (SST-2) and CLIP
   read the words, CLIP reads the image, Whisper transcribes speech (the transcript is
   added to the caption), and wav2vec2 listens to the voice.
2. **Decide with a trained classifier.** Logistic-regression heads trained on MVSA-Single
   tweets combine the frozen text and image features, one head for each combination of
   inputs that can be present.
3. **Check the intent.** A few-shot language model (Qwen2.5-1.5B-Instruct) reads for
   sarcasm, negation and mixed opinions and is averaged with the classifier. An irony
   detector reverses a positive reading only when it is very sure. Both use strict
   thresholds so ordinary tweets are not hurt (see [Results](#hard-sentences-and-the-accuracy-trade-off)).
4. **Add the voice.** A classifier trained on acted speech-emotion recordings listens to
   *how* the speech sounds and nudges the decision at a small fixed weight, only when
   real speech is detected. A clash between the words and the tone is reported.
5. **Explain.** A fixed template, or optionally the language model, describes the result
   from the facts above. It cannot change the label.

### Models

| Role | Model | Trained in this project? |
|---|---|---|
| Words (tweets) | [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | used as a feature extractor |
| Words (general) | [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english) | used as a feature extractor |
| Image, and caption-image match | [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) | used as a feature extractor |
| Speech to text | [`openai/whisper-tiny.en`](https://huggingface.co/openai/whisper-tiny.en) | pretrained |
| Voice features | [`facebook/wav2vec2-base`](https://huggingface.co/facebook/wav2vec2-base) | used as a feature extractor |
| Intent (sarcasm, mixed) | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | few-shot prompt |
| Irony | [`cardiffnlp/twitter-roberta-base-irony`](https://huggingface.co/cardiffnlp/twitter-roberta-base-irony) | pretrained |
| **Text + image decision** | logistic-regression heads, `models/fusion_heads.joblib` | **yes**, on MVSA-Single |
| **Voice tone** | logistic-regression head, `models/voice_head.joblib` | **yes**, on 4 speech-emotion datasets |
| **Face expression** | logistic-regression head on CLIP, `models/face_head.joblib` | **yes**, on AffectNet faces |
| Finding the face in a picture | OpenCV Haar cascade (ships with OpenCV) | pretrained |

Also trained, for comparison: an end-to-end fine-tune of RoBERTa + CLIP on a Kaggle GPU,
an attention fusion network trained from scratch, and a positive-vs-negative model. None
of them beat the deployed classifier, so the faster one is used.

## Tech stack

| Layer | Technology |
|---|---|
| Models | PyTorch, Hugging Face Transformers, scikit-learn |
| Audio and images | librosa, soundfile, ffmpeg (through imageio-ffmpeg), Pillow, pillow-heif |
| Backend | Flask REST API |
| Frontend | React 19, Vite, plain CSS |
| Streaming | Dask distributed (`LocalCluster`) |
| Storage and analytics | Apache Parquet (pyarrow, zstd), DuckDB |
| GPU training | Kaggle notebooks |
| Demo recording | Playwright, ffmpeg |

## Project structure

```
undertone-multimodal-sentiment/
├── app.py                  Flask server: REST API, serves the React page
├── share.ps1               starts the app and gives it a public https link (Cloudflare tunnel)
├── requirements.txt
├── src/                    the analysis pipeline
│   ├── pipeline.py         analyze_post(text, image_path, audio_path): the entry point
│   ├── tweet_text.py       tweet-RoBERTa reader
│   ├── text_model.py       SST-2 reader
│   ├── image_model.py      CLIP reader and image loader (HEIC, AVIF, ...)
│   ├── face_reader.py      face finder and face-expression reader for close-ups
│   ├── audio_model.py      Whisper transcription and audio loader (MP3, M4A, ...)
│   ├── voice_tone.py       voice-tone classifier
│   ├── learned_fusion.py   features shared by training and inference
│   ├── llm_judge.py        language-model intent reader
│   ├── irony.py            irony detector
│   ├── fusion.py           rule-based fallback and disagreement checks
│   └── explain.py          plain-language explanation
├── models/                 trained classifiers used by the app
├── frontend/               React source (Vite)
├── web/
│   ├── dist/               built React page (served by Flask)
│   ├── media/              demo GIF and MP4
│   └── index.html          earlier single-file page, served at /classic
├── stream/                 big-data streaming layer
│   ├── producer.py         replays tweets as micro-batches
│   ├── processor.py        Dask cluster that analyses the stream
│   ├── stream_tasks.py     work done by each Dask worker
│   ├── run_stream.py       runs producer and processor together
│   └── analytics.py        DuckDB SQL over the Parquet lake
├── extract_*.py            feature extraction (frozen models)
├── train*.py               training scripts
├── eval_*.py               every evaluation reported below
├── tests/                  pytest suite (quick API checks and real-model checks)
├── results/                measured numbers (JSON)
├── challenge/              15 hand-written hard sentences
├── kaggle_job/             GPU fine-tuning script and its results
├── samples/                example image, audio and posts
├── tools/record_demo.py    re-records the demo GIF and MP4
├── demo.py, run_batch.py   command-line demo and batch runner
└── make_samples.py         regenerates the files in samples/
```

Not in the repository (see [Reproduce the training](#reproduce-the-training)): the
datasets (`data/`), the stream output (`lake/`) and the 530 MB fine-tuned checkpoint.

## Getting started

### Requirements

- Python 3.10 or newer (developed on 3.13)
- About 5 GB of free disk space for the pretrained models (downloaded on first run);
  about 2 GB without the optional Qwen intent reader (see below)
- 8 GB of RAM or more; no GPU needed
- Node.js is **not** needed to run the app (the built page is included)

### Install and run

```powershell
git clone https://github.com/OMD-123/undertone-multimodal-sentiment.git
cd undertone-multimodal-sentiment
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**. On the first run the pretrained models download to
`~/hf_cache` (set `HF_HOME` to change it), which takes a while; the menu bar shows
"Models ready" when they are loaded. After that, a caption plus image takes about a
second, and posts with speech take 10 to 40 seconds on a CPU.

| Environment variable | Effect |
|---|---|
| `HF_HOME` | where the pretrained models are cached (default `~/hf_cache`) |
| `SENTIMENT_DEEP_TEXT=0` | skip the Qwen intent reader (no 2.9 GB download): faster, but sarcasm is caught less often (6 / 15 hard sentences instead of 13 / 15) |

## Share it with a public link

The models need about 5 GB of memory, which free cloud hosts no longer offer (Hugging
Face's free CPU tier now needs a paid plan; Vercel, Render and Railway free tiers are too
small). The free way to let others open the app is to run it on this laptop and expose it
through a [Cloudflare quick tunnel](https://try.cloudflare.com/): no account, no cost, a
public `https://<random words>.trycloudflare.com` address.

Install the tunnel tool once:

```powershell
winget install --id Cloudflare.cloudflared
```

(winget asks for administrator rights. Without them, download `cloudflared-windows-amd64.exe`
from the [official releases](https://github.com/cloudflare/cloudflared/releases), check its
SHA-256 against the one in the release notes, rename it `cloudflared.exe` and put it in a
folder on your PATH.)

Close other heavy programs (for example a browser with many tabs) first: with less than
about 4 GB of free memory the models take several minutes instead of one or two to load.

Then, from the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File share.ps1
```

The script starts the app (or reuses one already running on port 5000), waits until the
models are loaded, then prints the public address. Anyone with the address can use the
app while that window is open and the laptop is awake and online; Ctrl+C stops the link
and the app. The address changes every time, and nothing is stored: uploads are deleted
after each request. Posts are analysed one at a time, so several visitors at once wait in
turn.

## Using the web app

1. **Add a post** in the Workbench: type a caption, drop an image or audio file anywhere
   on the page (or click to browse, or paste with Ctrl+V), or press **Record voice** to
   record up to 30 seconds from the microphone.
2. **Analyse** with the button or **Ctrl+Enter**. The live trace shows each step running.
   With an empty form, the result card offers one-click examples (sarcasm, a misleading
   caption, everything agreeing, caption only).
3. **Read the result.** The verdict, confidence, a negative-to-positive meter and a strip
   of signals (caption, spoken words, image, voice tone) with a **"signals conflict"**
   badge when they disagree. Then five tabs:

   | Tab | Shows |
   |---|---|
   | Summary | class probabilities and the explanation |
   | Readers | what each model read, the speech transcript and the voice tone |
   | Checks | modality disagreement, sarcasm cue, irony detector, caption-image match |
   | Trace | every pipeline step with its real timing |
   | Raw | the full JSON result |

4. **Download** any result as JSON, and click earlier results in the history to view them again.

The page also shows the headline accuracy figures, the hard-sentence examples (click one
to try it) and the live stream panel. The full accuracy table and the limits are in this
README (see Results and Limitations).

## REST API

| Method and path | Description |
|---|---|
| `POST /api/analyze` | analyse a post (multipart form data, below) |
| `GET /api/health` | `{"ready": true, "error": null}` once the models are loaded |
| `GET /api/metrics` | measured accuracy used by the page |
| `GET /api/stream` | live stream summary from the Parquet lake |

`POST /api/analyze` fields: `text` (caption), `image` (file), `audio` (file) and
`explain` (`template` or `llm`). At least one of caption, image or audio is required.

```powershell
curl.exe -F "text=Oh great, another delay. Just what I needed." `
         -F "image=@samples/sad.png" -F "audio=@samples/speech_sarcastic.wav" `
         http://127.0.0.1:5000/api/analyze
```

Main fields of the response:

| Field | Meaning |
|---|---|
| `label`, `confidence` | POSITIVE, NEUTRAL, NEGATIVE or MIXED, and how sure |
| `valence` | -1 (negative) to +1 (positive) |
| `learned_probs` | probabilities from the trained classifier |
| `modalities` | each reader's label, valence and confidence (`text`, `image`, `audio`) |
| `audio_transcript`, `voice` | Whisper transcript, and voice tone with its probabilities |
| `incongruence`, `sarcasm_likely` | how much the parts disagree, and the sarcasm cue |
| `irony_probability`, `irony_reversed` | irony detector score, and whether it reversed the label |
| `trace` | each step with `status` and `ms` |
| `explanation` | plain-language explanation and its source (`template` or `llm`) |
| `latency_s` | total time for the request |

## Command line

```powershell
python demo.py --no-llm                                        # scenarios built from samples/
python src/pipeline.py --text "Best day ever!" --image samples/sad.png
python run_batch.py samples/posts.jsonl results.jsonl          # JSONL in, JSONL out, with throughput
```

## Tests

```powershell
pytest              # quick checks of the web API: about 2 seconds, no model is loaded
pytest -m models    # the real models on new inputs: a few minutes, needs ~6 GB of free memory
```

| File | What it checks |
|---|---|
| `tests/test_api.py` | Pages and endpoints answer; an empty post is refused; captions are trimmed; uploads are saved under random names in a temporary folder and deleted afterwards, whatever the user named them; uploads over the size limit get `413`; a failure inside the pipeline returns a clear error. The models are replaced by a stand-in. |
| `tests/test_external_inputs.py` | Inputs from outside every training set: new sentences (positive, negative, sarcastic), pictures drawn at test time (sad and smiling faces, a picture with no feeling; the calm cartoon face is a recorded known limitation), 90 real AffectNet test photos (neutral, happy, sad), a caption with a picture, an unreadable picture next to a caption, and two text-to-speech voice clips in WAV and MP3 (`tests/data`). |

## Reproduce the training

The trained classifiers are already in `models/`, so this is only needed to retrain or
re-run the evaluations.

### 1. Download the datasets

The Kaggle downloads need the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) with your
own API token.

```powershell
# MVSA-Single: tweets with images, labelled for text and image sentiment
kaggle datasets download -d vincemarcs/mvsasingle -p data
Expand-Archive data/mvsasingle.zip data/mvsa_single

# Acted speech emotion: RAVDESS, CREMA-D, SAVEE and TESS
kaggle datasets download -d dmitrybabko/speech-emotion-recognition-en -p data/voice
Expand-Archive data/voice/speech-emotion-recognition-en.zip data/voice/sers

# AffectNet face photos (only for the face-expression reader)
kaggle datasets download -d fatihkgg/affectnet-yolo-format -p data/affectnet
Expand-Archive data/affectnet/affectnet-yolo-format.zip data/affectnet

# TweetEval irony (only for eval_irony.py)
New-Item -ItemType Directory -Force challenge/tweeteval_irony | Out-Null
foreach ($f in "train_text","train_labels","val_text","val_labels","test_text","test_labels") {
  Invoke-WebRequest "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/irony/$f.txt" -OutFile "challenge/tweeteval_irony/$f.txt"
}
```

### 2. Text + image classifier

```powershell
python extract_features.py    # frozen CLIP and SST-2 features -> data/mvsa_features.npz
python extract_roberta.py     # tweet-RoBERTa features -> data/mvsa_roberta.npz
python train.py               # compares every model on 5 splits -> results/mvsa_metrics.json
python train_final.py         # fits the deployed heads on all data -> models/fusion_heads.joblib
python eval_binary.py         # positive vs negative and the ensemble -> results/binary_and_ensemble.json
python train_nn.py            # attention fusion network from scratch -> results/own_fusion_net.json
```

### 3. Voice-tone classifier

```powershell
python extract_voice.py       # wav2vec2 features -> data/voice_features.npz
python train_voice.py         # unseen-speaker and held-out-collection tests -> models/voice_head.joblib
```

### 4. Sarcasm, irony and hard sentences

```powershell
python eval_hard.py           # full text path on challenge/hard_cases.tsv
python eval_judge.py          # language-model judge alone
python eval_combo_hard.py     # ways of combining classifier, judge and irony detector
python eval_combo_mvsa.py     # check that the additions do not hurt ordinary tweets
python eval_irony.py          # irony detector on the TweetEval test set
```

### 5. Face-expression reader

```powershell
python extract_faces.py       # CLIP features of the faces, and of the faces cut out of tweet pictures
python train_face.py          # chooses its settings, tests once -> models/face_head.joblib, results/face_metrics.json
```

### 6. End-to-end fine-tune on a Kaggle GPU (optional)

`kaggle_job/train_kaggle.py` fine-tunes RoBERTa and CLIP together. Change `id` in
`kaggle_job/kernel-metadata.json` to your own Kaggle username, then run
`kaggle kernels push -p kaggle_job`. The results from our run are in `kaggle_job/output/`.

## Results

### Text + image on MVSA-Single

2,592 tweets whose text label and image label agree (724 negative, 470 neutral, 1,398
positive). 5 random 70/10/20 splits, mean ± standard deviation. Always guessing the most
common label scores 0.539.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Text, SST-2 zero-shot | 0.547 ± 0.016 | 0.473 ± 0.022 |
| Image, CLIP zero-shot | 0.490 ± 0.021 | 0.449 ± 0.021 |
| Text+image, hand-set rule fusion | 0.531 ± 0.018 | 0.452 ± 0.020 |
| Text, tweet-RoBERTa zero-shot | 0.674 ± 0.011 | 0.648 ± 0.011 |
| Text+image + logistic regression | 0.778 ± 0.019 | 0.729 ± 0.022 |
| Text (with tweet-RoBERTa) + logistic regression | 0.805 ± 0.004 | 0.758 ± 0.013 |
| **Text+image (with tweet-RoBERTa) + logistic regression (deployed)** | **0.827 ± 0.014** | **0.789 ± 0.016** |
| Same + MLP | 0.820 ± 0.010 | 0.782 ± 0.014 |
| Same, logistic regression and MLP averaged | 0.827 ± 0.008 | 0.790 ± 0.008 |
| Our own attention fusion network (modality dropout) | 0.796 ± 0.005 | 0.754 ± 0.008 |
| Our own attention fusion network (no modality dropout) | 0.809 ± 0.016 | 0.776 ± 0.013 |
| RoBERTa + CLIP fine-tuned end to end (Kaggle GPU) | 0.829 ± 0.013 | 0.792 ± 0.008 |

- **Training matters most:** the trained heads gain 25 to 30 points over the zero-shot readers.
- **Nothing beats about 0.83.** The end-to-end fine-tune (0.829) is within noise of the
  frozen-feature classifier (0.827), and our own fusion network is slightly worse. The
  ceiling is most likely the noisy MVSA labels, not the model, so the simple classifier
  is deployed because it is fast.
- **Positive vs negative only** (neutral tweets left out, 5 splits): **0.895 ± 0.004**
  accuracy, macro-F1 0.884, against 0.659 for guessing. This is a different and easier
  task than the three-way result and is reported separately.
- The hand-set rule fusion does not transfer to real data (0.531) and is kept only as a
  fallback.

### Hard sentences and the accuracy trade-off

15 hand-written hard cases (`challenge/hard_cases.tsv`):

| Method | Correct |
|---|---|
| Trained classifier alone | 6 / 15 |
| LLM judge alone | 10 / 15 |
| Classifier + judge + irony reversal + mixed option, loose thresholds | 13 / 15 |
| Same, final strict thresholds | 13 / 15 |

With the final thresholds the two misses are both mixed sentences ("The movie was so bad
that it was good." and "The interface is beautiful, but the application crashes every
time."), each labelled negative instead of mixed. The strict mixed threshold, needed to
protect ordinary tweets, means the mixed label rarely fires.

The same additions cost accuracy on ordinary tweets, measured on 100 held-out MVSA tweets
(a small sample, roughly ±4 points):

| Setting | Ordinary tweets | Hard cases |
|---|---|---|
| Classifier alone | 0.820 | 6 / 15 |
| Classifier + judge, averaged | 0.870 | 10 / 15 |
| + mixed and irony with loose thresholds | 0.640 to 0.750 | 13 / 15 |
| **+ mixed needs judge ≥ 0.8, irony reversal needs ≥ 0.9 (final)** | **0.830** | **13 / 15** |

The strict thresholds were chosen on these same 100 tweets and 15 cases, so the final row
is optimistic. 15 cases are too few to claim a general accuracy; they show the direction
of the effect, not a score. `SENTIMENT_DEEP_TEXT=0` keeps the classifier only, which is
the accuracy-first setting.

The irony detector alone is a modest model: AUC 0.794 and F1 0.657 on the public TweetEval
irony test set (threshold picked on its validation split).

### Voice tone

Trained on 5,268 acted speech clips from 121 speakers (RAVDESS, CREMA-D, SAVEE, TESS),
mapped to negative / neutral / positive, with surprise left out. Always guessing negative
scores 0.652.

| Test | Accuracy | Macro-F1 | Guessing |
|---|---|---|---|
| Unseen speakers, 5-fold | 0.763 | 0.715 | 0.652 |
| Held-out collection: CREMA-D | 0.708 | 0.464 | 0.689 |
| Held-out collection: RAVDESS | 0.716 | 0.639 | 0.615 |
| Held-out collection: SAVEE | 0.752 | 0.692 | 0.571 |
| Held-out collection: TESS | 0.691 | 0.491 | 0.653 |

The tone model works on new speakers but transfers weakly to new recording setups, so it
is combined at a small fixed weight (0.15). It only understands human speech, so it is
used only when speech was detected, and a tone-only label is never produced. It also
misreads the synthetic text-to-speech voice in `samples/`, which is why a words-versus-tone
clash is shown as information and does not raise the sarcasm flag.

### Faces

The picture classifier learned from tweet pictures, where close-up faces are rare, so a calm,
expressionless face was usually read as negative. A face-expression reader trained on
AffectNet now handles close-ups: OpenCV finds the face, the face is cut out and read through
CLIP, and that reading is blended with the picture classifier. Pictures with small faces
(crowds, people in a scene) keep the normal reading.

The settings were chosen on AffectNet's validation split and one half of the MVSA tweet
pictures, by one rule: the best result on faces while losing at most one point on tweet
pictures. The numbers below come from data used for no choice at all.

| | Before | After |
|---|---|---|
| AffectNet test faces (2,287): neutral faces recognised | 6.8% | **67.6%** |
| AffectNet test faces: accuracy | 65.6% | **77.5%** |
| AffectNet test faces: macro-F1 | 0.474 | **0.708** |
| MVSA tweet pictures (held-out half, 2,435): accuracy | 71.5% | 70.9% |

The face reader was used on 98% of the test faces and 5% of tweet pictures. The small loss on
tweet pictures is the trade-off: in MVSA, close-up selfies are almost always labelled positive
(only 5% neutral), even when the face itself is calm. Surprise was left out of training because
it can be good or bad news. Full numbers: `results/face_metrics.json`.

### Disagreement between image and caption

Tested on all 4,869 tweets, using "the annotators' text label and image label disagree" as
the ground truth (AUC 0.5 is chance): hand-set disagreement score 0.558 (0.594 for positive
vs negative), CLIP mismatch alone 0.548, learned 0.673 (0.728). Much of that disagreement in
MVSA is annotator noise, so this signal is only partly validated; a sarcasm dataset such as
MUStARD is needed to validate it properly.

## Big data: streaming layer

```
producer.py ──> lake/landing/*.jsonl ──> processor.py (Dask cluster) ──> lake/results/date=/hour=/*.parquet ──> DuckDB ──> web panel
(replayed tweets,   micro-batches          workers keep the models         columnar lake, zstd,                SQL on      /api/stream
 2 s per batch)     written atomically     loaded, one task per post       partitioned by date and hour        the files
```

```powershell
python stream/run_stream.py --rate 2 --minutes 3 --fresh    # needs the MVSA dataset in data/
python stream/analytics.py                                  # query the lake yourself
```

- **Ingestion:** `producer.py` replays MVSA tweets (caption + photo, optionally a voice
  clip) at a fixed rate as micro-batch files. Real social media feeds need API access, so
  this is a simulated firehose.
- **Processing:** `processor.py` runs a Dask `LocalCluster`. Each worker process loads the
  models once and runs several threads that share them. The same code scales out by
  pointing it at a Dask scheduler with more machines. Finished batch files move to
  `lake/processed/`, which works as a checkpoint: a restart resumes without processing a
  batch twice.
- **Storage:** results are appended to a Parquet lake (zstd), partitioned by date and hour,
  written atomically so readers never see half a file.
- **Analytics:** DuckDB queries the Parquet files directly, with no database server. The
  "Live stream" section of the web app shows throughput, latency, conflict share, a
  timeline by label and the latest posts, refreshing every two seconds. The Dask dashboard
  runs at http://127.0.0.1:8787 during a run.

Kafka and Spark were deliberately not used because both need Java. The landing folder plays
the role of the message topic and could be swapped for Redis Streams or a Kafka-compatible
broker without changing the per-post work.

**Measured run on a laptop** (3 minutes at 1.5 posts per second, 270 posts, intent reader
off for throughput): 1 worker × 3 threads (free memory allowed one copy of the models,
about 2.2 GB), **1.14 posts per second sustained**, median compute 2.2 s per post, 0 errors,
91 Parquet files in 2 hour partitions. The input rate was above capacity, so a backlog of
up to 19 batches built up and drained after the stream ended; end-to-end latency was 20.5 s
median and 57 s at the 95th percentile. A lower rate or more workers removes the backlog.

As a wiring check, on the 150 streamed tweets whose annotators agreed, the stream's label
matched the annotators 99.3% of the time. Those tweets were used for training, so this
only shows the pipeline is connected correctly; it is not an accuracy figure.

## Frontend development (React)

The page is a React 19 app built with Vite in `frontend/`. The production build is
committed in `web/dist`, so Node.js is only needed to change the page.

```powershell
cd frontend
npm install          # once
npm run dev          # live-reload page at http://localhost:5173 (keep python app.py running for the API)
npm run build        # writes web/dist, which Flask serves
```

| File | Role |
|---|---|
| `src/App.jsx` | page layout; shares the run state between the workbench and the first-screen code panel |
| `src/components/Workbench.jsx` | post form: caption, drag and drop, paste, microphone recording, examples, submit |
| `src/components/Result.jsx` | result card: verdict, sentiment meter, signals, tabs, history |
| `src/components/Hero.jsx` | first screen and the animated pipeline trace |
| `src/components/RunSteps.jsx` | step-by-step trace with timings |
| `src/components/LiveStream.jsx` | big-data panel, polls `/api/stream` |
| `src/components/Sections.jsx`, `Header.jsx` | headline numbers, demo, how it works, menu, footer |
| `src/hooks.js` | `useHealth`, `useMetrics`, `useStreamSummary`, `useRecorder`, `useObjectUrl` |
| `src/data.js`, `src/lib.js`, `src/styles.css` | fixed content, helpers, styles |

The earlier single-file version of the page (plain HTML and JavaScript) is still served at
`/classic`.

### Re-recording the demo

With the app running and the models loaded:

```powershell
pip install playwright
playwright install chromium-headless-shell
python tools/record_demo.py        # writes web/media/demo.mp4, demo-poster.jpg and demo.gif
```

The recording plays 1.6 times faster than real time, and any wait for the models is
fast-forwarded with a label on screen.

## Limitations

- **No dataset has text, image and voice together.** The three-way combination has never
  been measured as a whole; the text+image classifier and the voice model were each
  evaluated on their own data, and the voice weight is set by hand.
- **Acted emotion is easier than real conversation,** and the speech clips in `samples/`
  are synthetic. They show the pipeline runs and say nothing about accuracy.
- **English only,** and MVSA-Single has about 4,900 tweets. The tweet-RoBERTa model was
  pretrained on tweets, and overlap with MVSA's source tweets cannot be ruled out.
- **Faces:** about one in three calm faces is still read as positive or negative, and the face
  finder can miss faces that are small, turned sideways or partly covered.
- **Labels follow the annotators.** MVSA labels are noisy and the classifier learns that
  noise; this is the likely reason every model stops near 0.83.
- **Conflicting signals.** When caption, image and voice disagree, the words decide and the
  confidence can be higher than it should be. The "signals conflict" badge marks these posts.
- **Speed.** CPU only; the language-model judge adds about 3 to 7 seconds per post. In the
  streaming layer it is switched off for throughput.
- **Streaming is simulated and single-machine.** The stream replays stored tweets, and the
  measured run used one Dask worker because of the laptop's free memory; multi-machine
  scaling is supported by Dask but has not been run.
- **The explanation model** can occasionally describe a result inaccurately; the label never
  depends on it.

## Acknowledgements

- **MVSA-Single:** T. Niu, S. Zhu, L. Pang and A. El Saddik, "Sentiment Analysis on
  Multi-view Social Data", MMM 2016 (Kaggle mirror `vincemarcs/mvsasingle`).
- **Speech emotion:** RAVDESS, CREMA-D, SAVEE and TESS (Kaggle collection
  `dmitrybabko/speech-emotion-recognition-en`).
- **TweetEval** irony benchmark by Cardiff NLP.
- **AffectNet:** A. Mollahosseini, B. Hasani and M. H. Mahoor, "AffectNet: A Database for Facial
  Expression, Valence, and Arousal Computing in the Wild", IEEE Transactions on Affective
  Computing, 2017 (Kaggle mirror `fatihkgg/affectnet-yolo-format`).
- Pretrained models from Hugging Face: Cardiff NLP, OpenAI (CLIP, Whisper), Meta (wav2vec2),
  Qwen and the DistilBERT SST-2 model.

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets and
pretrained models it uses are not part of the repository and keep their own licenses and
terms of use.
