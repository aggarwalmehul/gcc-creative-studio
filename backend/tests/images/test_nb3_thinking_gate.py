"""NB3_THINKING_GATE_V1: thinkingConfig only sent when NB3_THINKING_LEVEL_ENABLED=true."""
from src.images import nano_banana_3_adapter as a


def test_default_skips_thinking(monkeypatch):
    monkeypatch.delenv("NB3_THINKING_LEVEL_ENABLED", raising=False)
    cfg = {}
    a._maybe_add_thinking_config(cfg, "LOW")
    assert "thinkingConfig" not in cfg


def test_enabled_sends_thinking(monkeypatch):
    monkeypatch.setenv("NB3_THINKING_LEVEL_ENABLED", "true")
    cfg = {}
    a._maybe_add_thinking_config(cfg, "LOW")
    assert cfg["thinkingConfig"] == {"thinkingLevel": "LOW"}


def test_none_never_sends(monkeypatch):
    monkeypatch.setenv("NB3_THINKING_LEVEL_ENABLED", "true")
    cfg = {}
    a._maybe_add_thinking_config(cfg, None)
    assert cfg == {}
