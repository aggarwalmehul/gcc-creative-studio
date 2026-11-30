"""CONCAT_FOLDER_ID_V1: start_video_concatenation_job reads request_dto.folder_id (OUTPUT_FOLDER_V1),
so ConcatenateVideosDto must declare it."""
import pytest

from src.videos.dto.concatenate_videos_dto import (
    ConcatenateVideosDto,
    ConcatenationInput,
)


def _inputs():
    return [
        ConcatenationInput(type="media_item", id=1),
        ConcatenationInput(type="media_item", id=2),
    ]


def test_folder_id_defaults_to_none():
    dto = ConcatenateVideosDto(workspace_id=1, name="Concat", inputs=_inputs())
    assert dto.folder_id is None


def test_folder_id_is_accepted():
    dto = ConcatenateVideosDto(
        workspace_id=1, name="Concat", inputs=_inputs(), folder_id=7
    )
    assert dto.folder_id == 7


def test_folder_id_must_be_positive():
    with pytest.raises(Exception):
        ConcatenateVideosDto(
            workspace_id=1, name="Concat", inputs=_inputs(), folder_id=0
        )
