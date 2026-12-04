"""MERGE_V261203_V1: Firebase-first verification when AUTH_FIREBASE_ALL_ENVS=true (production setting)."""
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from firebase_admin import auth as fb_auth

from src.auth import auth_guard


@pytest.fixture(autouse=True)
def _firebase_all_envs(monkeypatch):
    monkeypatch.setenv("AUTH_FIREBASE_ALL_ENVS", "true")


@pytest.mark.anyio
async def test_valid_firebase_token_skips_oidc():
    oidc = AsyncMock()
    with patch.object(auth_guard.auth, "verify_id_token", return_value={"email": "a@example.com"}), \
            patch.object(auth_guard, "_verify_oidc_token", oidc):
        result = await auth_guard._verify_identity_token("tok")
    assert result["email"] == "a@example.com"
    oidc.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("err", [fb_auth.ExpiredIdTokenError("Token expired", cause=None),
                                 fb_auth.InvalidIdTokenError("Bad token", cause=None)])
async def test_rejected_firebase_token_returns_401(err):
    with patch.object(auth_guard.auth, "verify_id_token", side_effect=err), \
            patch.object(auth_guard, "_verify_oidc_token", AsyncMock(side_effect=ValueError("Wrong issuer."))):
        with pytest.raises(HTTPException) as exc:
            await auth_guard._verify_identity_token("tok")
    assert exc.value.status_code == 401
