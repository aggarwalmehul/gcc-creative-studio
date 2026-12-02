"""CLASSIFY_QUOTE_STYLE_V1: an error that carries Google's own reason shows that reason, whichever quote
style Python printed (a message with an apostrophe is printed inside double quotes)."""
from src.videos.veo_service import _classify_generation_error as classify

DOUBLE = (
    "Error code: 400 - {'error': {'message': \"The input could not be submitted. This input contains certain "
    "prominent individuals that violate Google's Responsible AI practices. Try a different image.\", "
    "'status': 'INVALID_ARGUMENT'}}"
)
SINGLE = "Error code: 400 - {'error': {'message': 'Interpolation duration 15 seconds exceeds maximum duration 10 seconds.'}}"
BLOCKED_REASON = (
    "Error code: 400 - {'error': {'message': \"Unable to show the generated video. The output contains certain "
    "restricted individuals that violate Google's Responsible AI practices. Try rephrasing the prompt.\", "
    "'code': 'content_blocked'}}"
)
BLOCKED_PLAIN = "Error code: 400 - {'error': {'code': 'content_blocked'}}"


def test_double_quoted_reason_is_shown():
    cat, text = classify(DOUBLE)
    assert cat == "invalid_request"
    assert "prominent individuals" in text
    assert "Adjust the inputs" not in text


def test_single_quoted_reason_still_shown():
    cat, text = classify(SINGLE)
    assert cat == "invalid_request" and "Interpolation duration" in text


def test_no_reason_keeps_the_generic_text():
    cat, text = classify("Error code: 400 - {'error': {'status': 'INVALID_ARGUMENT'}}")
    assert cat == "invalid_request" and "Adjust the inputs" in text


def test_blocked_with_a_reason_shows_the_reason():
    _, text = classify(BLOCKED_REASON)
    assert "restricted individuals" in text and "audio" not in text


def test_blocked_without_a_reason_keeps_the_audio_text():
    cat, text = classify(BLOCKED_PLAIN)
    assert cat == "content_policy_audio" and "audio" in text


def test_speech_edits_unchanged():
    assert classify("speech edits are not allowed")[0] == "content_policy_audio"


def test_capacity_unchanged():
    assert classify("429 RESOURCE_EXHAUSTED")[0] == "capacity_throttled"


def test_image_policy_unchanged():
    assert classify("the request violates usage guidelines")[0] == "content_policy_image"


def test_unknown_errors_unchanged():
    assert classify("boom") == ("generation_error", "Video generation failed. Please try again.")
