"""AUDIT_TRAIL_V1: persistence for audit events."""

from typing import Any

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.audit_model import AuditEvent, AuditEventModel
from src.database import get_db


class AuditEventRepository:
    def __init__(self, db: AsyncSession = Depends(get_db)):
        self.db = db

    async def add(self, **fields: Any) -> None:
        self.db.add(AuditEvent(**fields))
        await self.db.commit()

    async def list_recent(
        self, limit: int = 50, offset: int = 0, target_type: str | None = None
    ) -> list[AuditEventModel]:
        query = select(AuditEvent).order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc())
        if target_type:
            query = query.where(AuditEvent.target_type == target_type)
        result = await self.db.execute(query.limit(limit).offset(offset))
        return [AuditEventModel.model_validate(r) for r in result.scalars().all()]
