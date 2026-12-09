"""AUDIT_TRAIL_V1 tests."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.audit.audit_service import record_audit
from src.users.dto.user_create_dto import UserUpdateRoleDto
from src.users.user_model import UserRoleEnum
from src.users.user_service import UserService
from src.workspaces import workspace_service as ws


@pytest.mark.anyio
async def test_record_audit_never_raises():
    repo = MagicMock()
    repo.add = AsyncMock(side_effect=RuntimeError("db down"))
    await record_audit(repo, action="x", target_type="user", target_id=1)


@pytest.mark.anyio
async def test_role_change_records_old_and_new_roles():
    user_repo = AsyncMock()
    user_repo.get_by_id.return_value = MagicMock(roles=["user"])
    user_repo.update.return_value = MagicMock(id=7)
    audit = AsyncMock()
    svc = UserService(user_repo=user_repo, audit_repo=audit)
    actor = MagicMock(id=1, email="admin@example.com")
    await svc.update_user_role(
        7, UserUpdateRoleDto(roles=[UserRoleEnum.USER, UserRoleEnum.ADMIN]), actor=actor
    )
    kw = audit.add.await_args.kwargs
    assert kw["action"] == "user.role_changed" and kw["target_id"] == "7"
    assert kw["actor_user_id"] == 1 and kw["actor_email"] == "admin@example.com"
    assert kw["old_value"] == {"roles": ["user"]}
    assert set(kw["new_value"]["roles"]) == {"user", "admin"}


@pytest.mark.anyio
async def test_failed_role_change_is_not_recorded():
    user_repo = AsyncMock()
    user_repo.get_by_id.return_value = None
    audit = AsyncMock()
    svc = UserService(user_repo=user_repo, audit_repo=audit)
    assert await svc.update_user_role(7, UserUpdateRoleDto(roles=[UserRoleEnum.USER])) is None
    audit.add.assert_not_awaited()


@pytest.mark.anyio
async def test_delete_and_restore_are_recorded():
    user_repo = AsyncMock()
    user_repo.soft_delete.return_value = True
    user_repo.restore.return_value = True
    audit = AsyncMock()
    svc = UserService(user_repo=user_repo, audit_repo=audit)
    await svc.delete_user(7, deleted_by=1)
    assert audit.add.await_args.kwargs["action"] == "user.deleted"
    assert audit.add.await_args.kwargs["actor_user_id"] == 1
    await svc.restore_user(7, actor=MagicMock(id=2, email="a@example.com"))
    assert audit.add.await_args.kwargs["action"] == "user.restored"
    assert audit.add.await_args.kwargs["actor_user_id"] == 2


@pytest.mark.anyio
async def test_workspace_create_and_invite_are_recorded():
    wrepo = AsyncMock()
    wrepo.create.return_value = MagicMock(id=11)
    wrepo.get_by_id.return_value = MagicMock(owner_id=1)
    updated = MagicMock()
    updated.name = "Team"
    wrepo.add_member_to_workspace.return_value = updated
    urepo = AsyncMock()
    urepo.get_by_email.return_value = MagicMock(id=5, email="member@example.com", deleted_at=None)
    audit = AsyncMock()
    svc = ws.WorkspaceService(workspace_repo=wrepo, user_repo=urepo, email_service=MagicMock(), audit_repo=audit)
    owner = MagicMock(id=1, email="owner@example.com", roles=[UserRoleEnum.ADMIN])
    owner.name = "Owner"
    dto = MagicMock()
    dto.name = "Brand Team"
    await svc.create_workspace(owner, dto)
    kw = audit.add.await_args.kwargs
    assert kw["action"] == "workspace.created" and kw["workspace_id"] == 11 and kw["actor_user_id"] == 1
    role = next(r for r in ws.WorkspaceRoleEnum if getattr(r, "value", str(r)).lower() != "owner")
    invite = MagicMock(email="member@example.com", role=role)
    await svc.invite_user_to_workspace(9, invite, owner)
    kw = audit.add.await_args.kwargs
    assert kw["action"] == "workspace.member_added" and kw["target_id"] == "5" and kw["workspace_id"] == 9
    assert kw["new_value"]["email"] == "member@example.com"
