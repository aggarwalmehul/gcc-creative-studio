"""Shared fixtures for image tests."""
import pytest


@pytest.fixture(autouse=True)
def _nb3_thinking_enabled_for_upstream_tests(monkeypatch):
    # NB3_THINKING_GATE_V1: upstream tests expect thinkingConfig to be sent.
    monkeypatch.setenv("NB3_THINKING_LEVEL_ENABLED", "true")


# NB3_BILLING_LOG_V1: upstream NB3 tests must never emit billing rows.
import pytest as _pytest_nb3bl


@_pytest_nb3bl.fixture(autouse=True)
def _nb3_no_billing_log(monkeypatch):
    import src.images.nano_banana_3_adapter as _nb3_adapter_mod
    monkeypatch.setattr(_nb3_adapter_mod, "_nb3_log_usage", lambda raw, n: None)
