"""AUDIT_TRAIL_V1: record an audit event without ever failing the change being audited."""

import logging
from typing import Any

logger = logging.getLogger(__name__)


async def record_audit(
    repo: Any,
    *,
    action: str,
    target_type: str,
    target_id: Any = None,
    actor: Any = None,
    actor_id: int | None = None,
    workspace_id: int | None = None,
    old: dict[str, Any] | None = None,
    new: dict[str, Any] | None = None,
) -> None:
    try:
        await repo.add(
            actor_user_id=getattr(actor, "id", None) if actor is not None else actor_id,
            actor_email=getattr(actor, "email", None) if actor is not None else None,
            action=action,
            target_type=target_type,
            target_id=None if target_id is None else str(target_id),
            workspace_id=workspace_id,
            old_value=old,
            new_value=new,
        )
    except Exception as e:  # never block the audited change
        logger.warning("AUDIT_TRAIL_V1: could not record %s on %s %s: %s", action, target_type, target_id, e)
