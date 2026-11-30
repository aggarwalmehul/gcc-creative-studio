"""TTS_3_8_V1: model-specific handling for Gemini TTS (checked 30 Nov 2026).

- gemini-3.8 speaks its input verbatim (an instruction prefix and a [whispering] tag were both
  read out) and returns a finished RIFF WAV (24 kHz, mono, 16-bit). <short pause> / <long pause>
  are not spoken.
- gemini-3.1-flash-tts-preview treats the prefix as an instruction and returns raw L16 PCM.
"""
import io
import wave

_PREFIX = "Please read the following text: \n"


def speaks_verbatim(model) -> bool:
    return str(getattr(model, "value", model)).startswith("gemini-3.8")


def tts_prompt_text(model, prompt: str) -> str:
    return prompt if speaks_verbatim(model) else _PREFIX + prompt


def pcm_from_audio_bytes(data: bytes) -> bytes:
    """Return raw PCM whether the model sent raw PCM or a finished WAV."""
    if data[:4] != b"RIFF":
        return data
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            return w.readframes(w.getnframes())
    except Exception:
        return data[44:]  # canonical 44-byte header
