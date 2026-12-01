"""OMNI_IMAGE_REF_15S_V1: Omni 1.2 keeps 15 s with image references; video references, a source
video and an end frame still cap at 10 s.

Evidence (our own jobs): 3969 and 3935 (image references, 15 s requested) completed and 3969 measured
15.04 s with ffprobe; 3968 (start + end frame) failed at 10 s; 3848 (reference video) capped at 10 s."""
import pytest

from src.common.base_dto import GenerationModelEnum, ReferenceImageTypeEnum
from src.videos.dto.create_veo_dto import CreateVeoDto, ReferenceImageDto

OMNI = GenerationModelEnum.GEMINI_OMNI_1_2_FLASH
PROMPT = "A subject slowly turns toward the camera in soft daylight"


def _images(n):
    return [
        ReferenceImageDto(asset_id=100 + i, reference_type=ReferenceImageTypeEnum.ASSET)
        for i in range(n)
    ]


@pytest.mark.parametrize("n", [1, 2])
def test_image_references_keep_15s(n):
    dto = CreateVeoDto(
        workspace_id=1, prompt=PROMPT, generation_model=OMNI,
        duration_seconds=15, reference_images=_images(n),
    )
    assert dto.duration_seconds == 15


def test_reference_video_still_caps_at_10s():
    with pytest.raises(ValueError) as exc:
        CreateVeoDto(
            workspace_id=1, prompt=PROMPT, generation_model=OMNI, duration_seconds=15,
            reference_videos=[{"id": 55, "type": "source_asset"}],
        )
    assert "Maximum supported duration: 10s" in str(exc.value)


def test_end_frame_still_caps_at_10s():
    with pytest.raises(ValueError) as exc:
        CreateVeoDto(
            workspace_id=1, prompt=PROMPT, generation_model=OMNI, duration_seconds=15,
            end_image_asset_id={"id": 11, "type": "source_asset"},
        )
    assert "Maximum supported duration: 10s" in str(exc.value)


def test_source_video_still_caps_at_10s():
    with pytest.raises(ValueError) as exc:
        CreateVeoDto(
            workspace_id=1, prompt="", generation_model=OMNI, duration_seconds=15,
            source_video_asset_id={"id": 66, "type": "media_item", "index": 0},
        )
    assert "Maximum supported duration: 10s" in str(exc.value)
