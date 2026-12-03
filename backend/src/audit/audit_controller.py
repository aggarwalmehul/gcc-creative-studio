"""AUDIT_TRAIL_V1: admin-only read access to audit events."""

from fastapi import APIRouter, Depends, Query

from src.audit.audit_model import AuditEventModel
from src.audit.audit_repository import AuditEventRepository
from src.auth.auth_guard import RoleChecker
from src.users.user_model import UserRoleEnum

router = APIRouter(prefix="/api/audit-events", tags=["Audit"])


@router.get(
    "",
    response_model=list[AuditEventModel],
    summary="List audit events, newest first (Admin Only)",
    dependencies=[Depends(RoleChecker(allowed_roles=[UserRoleEnum.ADMIN]))],
)
async def list_audit_events(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    target_type: str | None = None,
    repo: AuditEventRepository = Depends(),
):
    return await repo.list_recent(limit=limit, offset=offset, target_type=target_type)
