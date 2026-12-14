"""
Generates small synthetic sample inputs so the pipeline can be exercised
end to end without real social media data:

  samples/happy.png   bright sunny scene, smiling face
  samples/sad.png     dark stormy scene, frowning face
  samples/calm.wav    slow, quiet, low-pitch tone (low arousal)
  samples/excited.wav fast, loud, high-pitch tone with vibrato (high arousal)
  samples/speech_*.wav  spoken sentences (only if a TTS engine is available)

For a real study, replace these with posts pulled from Twitter/X, Reddit,
YouTube, etc. (see README for dataset suggestions).
"""

import os
import wave

import numpy as np
from PIL import Image, ImageDraw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
os.makedirs(OUT, exist_ok=True)

SR = 16000


def draw_scene(path, mood):
    img = Image.new("RGB", (512, 512))
    d = ImageDraw.Draw(img)
    if mood == "happy":
        d.rectangle([0, 0, 512, 340], fill=(135, 206, 250))      # blue sky
        d.rectangle([0, 340, 512, 512], fill=(60, 179, 80))      # green grass
        d.ellipse([380, 40, 480, 140], fill=(255, 220, 0))       # sun
        face, mouth = (255, 224, 80), "smile"
    else:
        d.rectangle([0, 0, 512, 340], fill=(60, 60, 70))         # storm sky
        d.rectangle([0, 340, 512, 512], fill=(40, 40, 40))       # dark ground
        for x in range(0, 512, 24):                              # rain
            d.line([x, 0, x - 20, 340], fill=(150, 150, 170), width=2)
        face, mouth = (160, 160, 170), "frown"
    d.ellipse([156, 156, 356, 356], fill=face, outline=(0, 0, 0), width=4)
    d.ellipse([206, 216, 236, 246], fill=(0, 0, 0))
    d.ellipse([276, 216, 306, 246], fill=(0, 0, 0))
    if mouth == "smile":
        d.arc([196, 240, 316, 330], 20, 160, fill=(0, 0, 0), width=6)
    else:
        d.arc([196, 290, 316, 380], 200, 340, fill=(0, 0, 0), width=6)
    img.save(path)


def write_wav(path, signal):
    signal = np.clip(signal, -1, 1)
    pcm = (signal * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def synth_tone(duration, base_hz, amp, vibrato_hz=0.0, vibrato_depth=0.0, pulses_per_sec=0.0):
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    freq = base_hz * (1 + vibrato_depth * np.sin(2 * np.pi * vibrato_hz * t))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sig = amp * np.sin(phase)
    if pulses_per_sec > 0:
        sig *= 0.5 * (1 + np.sign(np.sin(2 * np.pi * pulses_per_sec * t)))
    return sig


def try_tts(text, path):
    """Best-effort offline TTS via Windows SAPI (pyttsx3) if available."""
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.save_to_file(text, path)
        engine.runAndWait()
        return os.path.exists(path)
    except Exception:
        return False


if __name__ == "__main__":
    draw_scene(os.path.join(OUT, "happy.png"), "happy")
    draw_scene(os.path.join(OUT, "sad.png"), "sad")
    write_wav(os.path.join(OUT, "calm.wav"), synth_tone(4, 130, 0.08))
    write_wav(os.path.join(OUT, "excited.wav"),
              synth_tone(4, 420, 0.7, vibrato_hz=6, vibrato_depth=0.08, pulses_per_sec=5))

    speech = {
        "speech_positive.wav": "I am so happy today, this is absolutely wonderful!",
        "speech_negative.wav": "I am really upset. This is terrible and I hate it.",
    }
    for name, text in speech.items():
        ok = try_tts(text, os.path.join(OUT, name))
        print(f"{name}: {'created' if ok else 'skipped (no TTS engine)'}")

    print("samples written to", OUT)
