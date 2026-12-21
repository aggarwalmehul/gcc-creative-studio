"""METADATA_FLASH_LITE_V1: gallery metadata defaults to Gemini 3.5 Flash-Lite."""
import importlib
import inspect
import pathlib

from pydantic import BaseModel

from src.common.base_dto import GenerationModelEnum

MODS = [
    "src.videos.dto.create_veo_dto",
    "src.images.dto.create_imagen_dto",
    "src.audios.dto.create_audio_dto",
]


def test_metadata_generation_model_defaults_to_flash_lite():
    found = 0
    for name in MODS:
        mod = importlib.import_module(name)
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if issubclass(cls, BaseModel) and cls.__module__ == name and "metadata_generation_model" in cls.model_fields:
                found += 1
                assert cls.model_fields.get("metadata_generation_model").default == GenerationModelEnum.GEMINI_3_5_FLASH_LITE, name
    assert found >= 3


def test_source_asset_upload_metadata_default():
    src = pathlib.Path(__file__).resolve().parents[1].joinpath("src/source_assets/source_asset_controller.py").read_text()
    assert "GenerationModelEnum.GEMINI_3_5_FLASH_LITE  # METADATA_FLASH_LITE_V1" in src
