"""Append-only audit trail.

Every write goes through record_event; the database itself rejects UPDATE
and DELETE on audit_events via triggers, so the trail cannot be rewritten
even if this layer is bypassed.
"""

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from app.auth import Actor
from app.schemas import AuditEventOut

# audit_events.case_id is NOT NULL; events with no single case (e.g. the
# case list) are recorded under this sentinel.
UNSCOPED_CASE_ID = "-"


def record_event(
    conn: sqlite3.Connection,
    case_id: str,
    actor: Actor,
    action: str,
    detail: dict[str, Any],
) -> None:
    conn.execute(
        """
        INSERT INTO audit_events
            (event_at, case_id, actor_id, actor_role, action, detail)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            case_id,
            actor.subject_id,
            actor.role,
            action,
            json.dumps(detail),
        ),
    )


def list_events(conn: sqlite3.Connection, case_id: str) -> list[AuditEventOut]:
    rows = conn.execute(
        """
        SELECT id, event_at, case_id, actor_id, actor_role, action, detail
        FROM audit_events WHERE case_id = ? ORDER BY id
        """,
        (case_id,),
    ).fetchall()
    return [
        AuditEventOut(
            id=r["id"],
            event_at=r["event_at"],
            case_id=r["case_id"],
            actor_id=r["actor_id"],
            actor_role=r["actor_role"],
            action=r["action"],
            detail=json.loads(r["detail"]),
        )
        for r in rows
    ]
