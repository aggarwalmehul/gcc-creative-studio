"""Shared fixtures for image tests."""
import pytest


@pytest.fixture(autouse=True)
def _nb3_thinking_enabled_for_upstream_tests(monkeypatch):
    # NB3_THINKING_GATE_V1: upstream tests expect thinkingConfig to be sent.
    monkeypatch.setenv("NB3_THINKING_LEVEL_ENABLED", "true")
