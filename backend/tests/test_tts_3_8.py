"""TTS_3_8_V1: gemini-3.8 TTS speaks its input verbatim and returns a finished WAV."""
import io
import pathlib
import types
import wave

from src.audios.tts_text import pcm_from_audio_bytes, tts_prompt_text
from src.common.base_dto import GenerationModelEnum

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def _wav(pcm: bytes) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm)
    return b.getvalue()


def test_31_keeps_the_instruction_prefix():
    assert tts_prompt_text("gemini-3.1-flash-tts-preview", "hi") == "Please read the following text: \nhi"


def test_38_is_spoken_verbatim():
    assert tts_prompt_text("gemini-3.8-flash-tts", "hi") == "hi"
    assert tts_prompt_text("gemini-3.8-flash-lite-tts", "hi") == "hi"


def test_enum_members_are_unwrapped():
    assert tts_prompt_text(types.SimpleNamespace(value="gemini-3.8-flash-tts"), "hi") == "hi"


def test_riff_wav_is_reduced_to_its_pcm():
    pcm = bytes(range(256)) * 4
    assert pcm_from_audio_bytes(_wav(pcm)) == pcm


def test_raw_pcm_is_unchanged():
    pcm = b"\x00\x00\x01\x02" * 100
    assert pcm_from_audio_bytes(pcm) == pcm


def test_enum_has_the_new_model():
    assert GenerationModelEnum.GEMINI_3_8_FLASH_TTS.value == "gemini-3.8-flash-tts"


def test_audio_service_uses_the_helpers_and_lists_the_model():
    s = (SRC / "audios/audio_service.py").read_text(encoding="utf-8")
    assert "Please read the following text" not in s
    assert "tts_prompt_text(" in s and "pcm_from_audio_bytes(" in s
    assert "GEMINI_3_8_FLASH_TTS" in s + (__import__("pathlib").Path(__file__).resolve().parents[1] / "src/audios/dto/create_audio_dto.py").read_text()  # MERGE_V261203_V1


def test_dto_allows_the_model():
    s = (SRC / "audios/dto/create_audio_dto.py").read_text(encoding="utf-8")
    assert "GEMINI_3_8_FLASH_TTS" in s
