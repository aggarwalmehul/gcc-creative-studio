"""NB3_BILLING_LOG_V1 tests."""
import asyncio
import base64
import inspect

import src.common.token_logger as tl
import src.images.nano_banana_3_adapter as ad

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()


def _raw(n_images=1, usage=True):
    parts = [{"inlineData": {"mimeType": "image/png", "data": PNG}} for _ in range(n_images)]
    raw = {"candidates": [{"content": {"parts": parts}}]}
    if usage:
        raw["usageMetadata"] = {"promptTokenCount": 120, "candidatesTokenCount": 1290, "totalTokenCount": 1500}
    return raw


def _capture(monkeypatch):
    calls = {"tokens": [], "units": []}

    def fake_tokens(platform, model, resp):
        calls["tokens"].append((platform, model, tl._normalize_usage_raw(resp)))

    def fake_units(platform, model, unit_type, quantity):
        calls["units"].append((platform, model, unit_type, quantity))

    monkeypatch.setattr(tl, "log_tokens", fake_tokens)
    monkeypatch.setattr(tl, "log_billing_units", fake_units)
    monkeypatch.setenv("BILLING_UNITS_ENABLED", "true")
    return calls


def _adapter(monkeypatch, raw):
    a = ad.NanoBanana3Adapter("proj", token_provider=lambda: "tok")

    async def fake_post(payload):
        return raw

    monkeypatch.setattr(a, "_post_generate_content", fake_post)
    monkeypatch.setattr(ad, "build_generate_payload", lambda **kw: {})
    monkeypatch.setattr(ad, "build_upscale_payload", lambda *args, **kw: {})
    return a


def test_generate_logs_tokens_and_images(monkeypatch):
    calls = _capture(monkeypatch)
    a = _adapter(monkeypatch, _raw(2))
    res = asyncio.run(a.generate_content(prompt="x"))
    assert len(res.images) == 2
    assert calls["tokens"] == [("creative-studio", "gemini-nano-banana-3", (120, 1290, 1500))]
    assert calls["units"] == [("creative-studio", "gemini-nano-banana-3", "images", 2.0)]


def test_upscale_logs_image_count(monkeypatch):
    calls = _capture(monkeypatch)
    a = _adapter(monkeypatch, _raw(1))
    outs = asyncio.run(a.upscale_images([(b"in", "image/png")], target_resolution="4K"))
    assert len(outs) == 1
    assert len(calls["tokens"]) == 1
    assert calls["units"] == [("creative-studio", "gemini-nano-banana-3", "images", 1.0)]


def test_missing_usage_logs_units_only(monkeypatch):
    calls = _capture(monkeypatch)
    a = _adapter(monkeypatch, _raw(1, usage=False))
    asyncio.run(a.generate_content(prompt="x"))
    assert calls["tokens"] == []
    assert len(calls["units"]) == 1


def test_billing_units_respect_flag(monkeypatch):
    calls = _capture(monkeypatch)
    monkeypatch.setenv("BILLING_UNITS_ENABLED", "false")
    a = _adapter(monkeypatch, _raw(1))
    asyncio.run(a.generate_content(prompt="x"))
    assert calls["units"] == []
    assert len(calls["tokens"]) == 1


def test_logging_failure_is_non_fatal(monkeypatch):
    _capture(monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("bq down")

    monkeypatch.setattr(tl, "log_tokens", boom)
    a = _adapter(monkeypatch, _raw(1))
    res = asyncio.run(a.generate_content(prompt="x"))
    assert len(res.images) == 1


def test_set_billing_user_accepts_object_and_string():
    class U:
        email = "someone@example.com"

    token = tl.current_user_email.set("unknown")
    try:
        ad.nb3_set_billing_user(U())
        assert tl.current_user_email.get() == "someone@example.com"
        ad.nb3_set_billing_user("other@example.com")
        assert tl.current_user_email.get() == "other@example.com"
        ad.nb3_set_billing_user(None)
        assert tl.current_user_email.get() == "unknown"
    finally:
        tl.current_user_email.reset(token)


def test_upscale_worker_accepts_user_email():
    from src.images import nb3_upscale_handlers as uh
    params = inspect.signature(uh._process_clean_upscale_in_background).parameters
    assert "user_email" in params
    assert params["user_email"].default is None
