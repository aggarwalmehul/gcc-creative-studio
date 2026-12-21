"""LAZY_BQ_V1 / HEALTH_V1 tests."""
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


def test_token_logger_import_does_not_load_bigquery():
    code = "import sys, src.common.token_logger; print('google.cloud.bigquery' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "False"


def _reset(monkeypatch, tl):
    monkeypatch.setattr(tl, "_bq", None)
    monkeypatch.setattr(tl, "_bq_init_done", False)


def test_get_bq_failure_is_cached(monkeypatch):
    from src.common import token_logger as tl
    import google.cloud.bigquery as bqmod
    _reset(monkeypatch, tl)
    calls = []

    def boom(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("no credentials")

    monkeypatch.setattr(bqmod, "Client", boom)
    assert tl._get_bq() is None
    assert tl._get_bq() is None
    assert len(calls) == 1


def test_get_bq_success_is_cached(monkeypatch):
    from src.common import token_logger as tl
    import google.cloud.bigquery as bqmod
    _reset(monkeypatch, tl)
    sentinel = object()
    calls = []

    def make(*args, **kwargs):
        calls.append(1)
        return sentinel

    monkeypatch.setattr(bqmod, "Client", make)
    assert tl._get_bq() is sentinel
    assert tl._get_bq() is sentinel
    assert len(calls) == 1


def test_health_and_healthz_routes_exist():
    from main import app
    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/health" in paths
    assert "/healthz" in paths
