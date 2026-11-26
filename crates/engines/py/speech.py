"""aipro speech worker: text -> WAV with Kokoro (kokoro-onnx) or Piper, on CPU.

NDJSON over stdin/stdout, one job per line:
  in   {"id", "kind": "kokoro"|"piper", "model": path, "voices": path?,
        "text", "voice"?, "lang"?, "speed"?, "out": wav path}
  out  {"id", "ok": true, "secs": float, "voice": str} | {"id", "ok": false, "error": str}
Models stay loaded between jobs (one per file).
"""

import json
import sys
import wave

_models: dict = {}

# Kokoro: aipro language -> (phonemizer language, default voice)
KOKORO = {
    "en": ("en-us", "af_heart"),
    "en-gb": ("en-gb", "bf_emma"),
    "es": ("es", "ef_dora"),
    "fr": ("fr-fr", "ff_siwis"),
    "it": ("it", "if_sara"),
    "pt": ("pt-br", "pf_dora"),
    "hi": ("hi", "hf_alpha"),
    "ja": ("ja", "jf_alpha"),
    "zh": ("cmn", "zf_xiaobei"),
}


def kokoro(job):
    from kokoro_onnx import Kokoro
    import soundfile as sf

    key = job["model"]
    if key not in _models:
        _models[key] = Kokoro(job["model"], job["voices"])
    lang = (job.get("lang") or "en").lower()
    phon, voice = KOKORO.get(lang, KOKORO.get(lang.split("-")[0], KOKORO["en"]))
    voice = job.get("voice") or voice
    samples, rate = _models[key].create(
        job["text"], voice=voice, speed=float(job.get("speed") or 1.0), lang=phon
    )
    sf.write(job["out"], samples, rate)
    return len(samples) / rate, voice


def piper(job):
    from piper import PiperVoice

    key = job["model"]
    if key not in _models:
        _models[key] = PiperVoice.load(job["model"])
    v = _models[key]
    speed = float(job.get("speed") or 1.0)
    with wave.open(job["out"], "wb") as w:
        try:  # piper-tts >= 1.3
            from piper import SynthesisConfig

            v.synthesize_wav(job["text"], w, syn_config=SynthesisConfig(length_scale=1.0 / speed))
        except ImportError:
            v.synthesize(job["text"], w, length_scale=1.0 / speed)
        frames, rate = w.getnframes(), w.getframerate()
    return frames / rate, key.rsplit("/", 1)[-1].removesuffix(".onnx")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        try:
            secs, voice = (kokoro if job["kind"] == "kokoro" else piper)(job)
            out = {"id": job["id"], "ok": True, "secs": secs, "voice": voice}
        except Exception as e:  # one bad job never ends the worker
            out = {"id": job.get("id"), "ok": False, "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
