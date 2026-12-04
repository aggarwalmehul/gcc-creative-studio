"""KEEP_ACTIVE_WORKSPACE_V1"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from src.workspaces import generation_workspace as gw

WS, USER = SimpleNamespace(id=5), SimpleNamespace(id=1)


def _auth(fails):
    auth = MagicMock()
    m = AsyncMock() if True else MagicMock()
    if fails:
        m.side_effect = HTTPException(403, "viewer")
    setattr(auth, "authorize_write", m)
    return auth


@pytest.mark.anyio
async def test_off_by_default(monkeypatch):
    monkeypatch.delenv("GENERATION_KEEP_ACTIVE_WORKSPACE", raising=False)
    assert await gw._keep_active_workspace(_auth(False), WS, USER) is False


@pytest.mark.anyio
async def test_writer_keeps_active_workspace(monkeypatch):
    monkeypatch.setenv("GENERATION_KEEP_ACTIVE_WORKSPACE", "true")
    assert await gw._keep_active_workspace(_auth(False), WS, USER) is True


@pytest.mark.anyio
async def test_viewer_still_routed_to_personal(monkeypatch):
    monkeypatch.setenv("GENERATION_KEEP_ACTIVE_WORKSPACE", "true")
    assert await gw._keep_active_workspace(_auth(True), WS, USER) is False
