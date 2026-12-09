"""VEO_EXTENSION_BILLING_V1: Veo extensions bill ~7s, not the requested duration."""
from types import SimpleNamespace

from src.common.schema.media_item_model import AssetRoleEnum
from src.videos.veo_service import VEO_EXTENSION_BILLED_SECONDS, _is_veo_extension


class _Dto(SimpleNamespace):
    def model_dump(self):
        return {"source_media_items": self.items}


def _model(omni=False):
    return SimpleNamespace(is_gemini_omni_model=omni)


def test_veo_extension_detected():
    dto = _Dto(generation_model=_model(), items=[{"media_item_id": 1, "role": AssetRoleEnum.VIDEO_EXTENSION_SOURCE}])
    assert _is_veo_extension(dto)


def test_role_as_plain_string_detected():
    dto = _Dto(generation_model=_model(), items=[{"role": AssetRoleEnum.VIDEO_EXTENSION_SOURCE.value}])
    assert _is_veo_extension(dto)


def test_plain_veo_not_extension():
    assert not _is_veo_extension(_Dto(generation_model=_model(), items=[]))


def test_omni_extension_untouched():
    dto = _Dto(generation_model=_model(omni=True), items=[{"role": AssetRoleEnum.VIDEO_EXTENSION_SOURCE}])
    assert not _is_veo_extension(dto)


def test_billed_seconds_cap():
    assert VEO_EXTENSION_BILLED_SECONDS == 7.0
    assert min(8.0, VEO_EXTENSION_BILLED_SECONDS) == 7.0
    assert min(4.0, VEO_EXTENSION_BILLED_SECONDS) == 4.0


def test_source_video_asset_counts_as_extension():
    dto = _Dto(generation_model=_model(), items=[], source_video_asset_id={"id": 7})
    assert _is_veo_extension(dto)


def test_omni_with_source_video_asset_untouched():
    dto = _Dto(generation_model=_model(omni=True), items=[], source_video_asset_id={"id": 7})
    assert not _is_veo_extension(dto)
