"""
Audio sentiment module.

Audio carries sentiment on two channels, and this module reads both:

  * WHAT is said (valence)  -> Whisper ASR transcribes the speech, then the
                               same sentiment model used for text scores it.
  * HOW it is said (arousal) -> librosa measures loudness, pitch movement and
                               speaking rate. High arousal means an excited or
                               agitated delivery; low arousal means calm/flat.

Arousal is not part of the fused valence score. It is passed to the fusion
layer, which uses it to judge how emphatic a post is and to help flag
sarcasm (a flat, calm voice saying positive words, or the reverse).
"""

from functools import lru_cache

import io
import subprocess
import time

import librosa
import numpy as np
import soundfile as sf
from transformers import pipeline

from text_model import ModalityResult, analyze_text

_ASR_MODEL = "openai/whisper-tiny.en"
_SR = 16000


@lru_cache(maxsize=1)
def _get_asr():
    return pipeline("automatic-speech-recognition", model=_ASR_MODEL)


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def acoustic_arousal(y: np.ndarray, sr: int = _SR) -> dict:
    """Estimate delivery intensity from the raw waveform. Returns a dict with
    individual cues and a combined arousal score in [0, 1]."""
    if len(y) == 0:
        return {"arousal": 0.0}

    rms = librosa.feature.rms(y=y)[0]
    loudness_db = float(20 * np.log10(np.mean(rms) + 1e-6))

    f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr)
    f0 = f0[np.isfinite(f0)]
    pitch_mean = float(np.mean(f0)) if len(f0) else 0.0
    pitch_std = float(np.std(f0)) if len(f0) else 0.0

    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    duration = len(y) / sr
    onset_rate = len(onsets) / duration if duration > 0 else 0.0

    # Map each cue onto [0, 1] using typical speech ranges, then average.
    loud_n = _clip01((loudness_db + 40) / 30)     # -40 dB quiet .. -10 dB loud
    pitch_n = _clip01(pitch_std / 60)             # 0 Hz flat .. 60 Hz animated
    rate_n = _clip01(onset_rate / 6)              # 0 .. 6 onsets/sec
    arousal = float(np.mean([loud_n, pitch_n, rate_n]))

    return {
        "arousal": arousal,
        "loudness_db": loudness_db,
        "pitch_mean_hz": pitch_mean,
        "pitch_std_hz": pitch_std,
        "onset_rate": onset_rate,
        "duration_s": duration,
    }


def load_audio(path: str, sr: int = _SR):
    """Mono waveform at `sr`. Uses the normal decoders first (WAV, FLAC, OGG,
    MP3); anything else (M4A, AAC, OPUS, WEBM, MP4 ...) goes through a bundled
    ffmpeg binary."""
    try:
        return librosa.load(path, sr=sr, mono=True)
    except Exception as first_error:
        try:
            import imageio_ffmpeg
            proc = subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path,
                 "-ac", "1", "-ar", str(sr), "-f", "wav", "-"],
                capture_output=True, timeout=120)
            if proc.returncode != 0 or not proc.stdout:
                raise RuntimeError(proc.stderr.decode(errors="ignore")[:200])
            y, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32")
            return y, sr
        except Exception as e:
            raise ValueError("Could not read this file as audio (corrupt or unsupported format).") from (e or first_error)


def analyze_audio(audio_path: str) -> ModalityResult:
    """Transcribe speech, score the transcript, and measure delivery."""
    y, sr = load_audio(audio_path)
    cues = acoustic_arousal(y, sr)
    t_tone = time.perf_counter()
    try:  # how the voice sounds, independent of the words (needs the trained voice model)
        from voice_tone import voice_probs
        vp = voice_probs(y, sr)
        if vp is not None:
            cues["voice_probs"] = [float(v) for v in vp]
    except Exception as e:
        cues["voice_error"] = str(e)
    cues["ms_tone"] = int((time.perf_counter() - t_tone) * 1000)

    t_asr = time.perf_counter()
    asr = _get_asr()
    transcript = asr(
        {"raw": y, "sampling_rate": sr},
        chunk_length_s=30,
        generate_kwargs={"max_new_tokens": 128},
    )["text"].strip()
    cues["ms_transcribe"] = int((time.perf_counter() - t_asr) * 1000)

    words = [w for w in transcript.replace("[", " ").replace("]", " ").split()
             if any(c.isalpha() for c in w)]
    if len(words) < 2:
        transcript = ""
        # Music, noise, or unintelligible audio: no verbal content to score.
        return ModalityResult(
            modality="audio",
            valence=0.0,
            confidence=0.0,
            raw_label="NO_SPEECH",
            details={"transcript": transcript, **cues},
        )

    text_res = analyze_text(transcript)
    return ModalityResult(
        modality="audio",
        valence=text_res.valence,
        confidence=text_res.confidence * 0.9,  # ASR errors add uncertainty
        raw_label=text_res.raw_label,
        details={"transcript": transcript, **cues},
    )


if __name__ == "__main__":
    import sys
    paths = sys.argv[1:] or ["../samples/speech_positive.wav"]
    for p in paths:
        r = analyze_audio(p)
        d = r.details
        print(f"{p}\n  transcript: {d.get('transcript')!r}")
        print(f"  valence={r.valence:+.2f} conf={r.confidence:.2f} ({r.raw_label}) "
              f"arousal={d.get('arousal', 0):.2f} pitch_std={d.get('pitch_std_hz', 0):.0f}Hz")
