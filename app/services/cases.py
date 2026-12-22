"""Case lifecycle logic: create, read, submit for review, review.

Review only records an approve/reject routing decision by a human analyst.
This service never issues refunds, freezes funds, or determines fraud.
"""

import sqlite3
from datetime import datetime, timezone

from app.auth import Actor
from app.schemas import (
    CaseCreate,
    CaseListItem,
    CaseOut,
    CaseStatus,
    ReviewCreate,
    ReviewOut,
)
from app.services import audit


class CaseNotFoundError(Exception):
    pass


class InvalidStateError(Exception):
    pass


def _to_out(row: sqlite3.Row) -> CaseOut:
    return CaseOut(
        case_id=row["case_id"],
        customer_id=row["customer_id"],
        transaction_id=row["transaction_id"],
        complaint_text=row["complaint_text"],
        allegation_type=row["allegation_type"],
        customer_reported_location=row["customer_reported_location"],
        status=row["status"],
        created_at=row["created_at"],
    )


def fetch_case(conn: sqlite3.Connection, case_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if row is None:
        raise CaseNotFoundError(case_id)
    return row


def list_cases(
    conn: sqlite3.Connection, actor: Actor
) -> list[CaseListItem]:
    """Analyst case index. The list read is itself audited (unscoped
    sentinel since it has no single case)."""
    rows = conn.execute(
        "SELECT case_id, allegation_type, status, created_at FROM cases "
        "ORDER BY created_at, case_id"
    ).fetchall()
    audit.record_event(
        conn, audit.UNSCOPED_CASE_ID, actor, "cases_listed",
        {"count": len(rows)},
    )
    conn.commit()
    return [
        CaseListItem(
            case_id=r["case_id"],
            allegation_type=r["allegation_type"],
            status=r["status"],
            created_at=r["created_at"],
        )
        for r in rows
    ]


def list_my_cases(
    conn: sqlite3.Connection, actor: Actor
) -> list[CaseListItem]:
    """Customer-scoped case index: only the caller's own cases. The
    list read is audited like the analyst index (unscoped sentinel)."""
    rows = conn.execute(
        "SELECT case_id, allegation_type, status, created_at FROM cases "
        "WHERE customer_id = ? ORDER BY created_at, case_id",
        (actor.subject_id,),
    ).fetchall()
    audit.record_event(
        conn, audit.UNSCOPED_CASE_ID, actor, "cases_listed",
        {"count": len(rows), "scope": "own"},
    )
    conn.commit()
    return [
        CaseListItem(
            case_id=r["case_id"],
            allegation_type=r["allegation_type"],
            status=r["status"],
            created_at=r["created_at"],
        )
        for r in rows
    ]


def fetch_case_for_actor(
    conn: sqlite3.Connection, actor: Actor, case_id: str
) -> sqlite3.Row:
    """Customers only ever see their own cases; an analyst sees all.
    A missing or foreign case both surface as CaseNotFoundError so a
    customer cannot probe for other people's case IDs."""
    row = fetch_case(conn, case_id)
    if actor.role == "customer" and row["customer_id"] != actor.subject_id:
        raise CaseNotFoundError(case_id)
    return row


def _next_case_id(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT case_id FROM cases ORDER BY case_id DESC LIMIT 1"
    ).fetchone()
    next_num = 1001 if row is None else int(row["case_id"].rsplit("-", 1)[1]) + 1
    return f"BFS-FRD-{next_num}"


def create_case(conn: sqlite3.Connection, actor: Actor, payload: CaseCreate) -> CaseOut:
    case_id = _next_case_id(conn)
    created_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO cases
            (case_id, customer_id, transaction_id, complaint_text,
             allegation_type, customer_reported_location, status, created_at)
        VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?)
        """,
        (
            case_id,
            actor.subject_id,
            payload.transaction_id,
            payload.complaint_text,
            str(payload.allegation_type),
            payload.customer_reported_location,
            created_at,
        ),
    )
    audit.record_event(
        conn,
        case_id,
        actor,
        "case_created",
        {"transaction_id": payload.transaction_id,
         "allegation_type": str(payload.allegation_type)},
    )
    conn.commit()
    return _to_out(fetch_case(conn, case_id))


def submit_for_review(conn: sqlite3.Connection, actor: Actor, case_id: str) -> CaseOut:
    row = fetch_case(conn, case_id)
    if row["status"] != CaseStatus.OPEN:
        raise InvalidStateError(
            f"case {case_id} is {row['status']}; only OPEN cases can be submitted"
        )
    conn.execute(
        "UPDATE cases SET status = ? WHERE case_id = ?",
        (str(CaseStatus.PENDING_HUMAN_REVIEW), case_id),
    )
    audit.record_event(conn, case_id, actor, "submitted_for_review", {})
    conn.commit()
    return _to_out(fetch_case(conn, case_id))


def review_case(
    conn: sqlite3.Connection, actor: Actor, case_id: str, payload: ReviewCreate
) -> ReviewOut:
    row = fetch_case(conn, case_id)
    if row["status"] != CaseStatus.PENDING_HUMAN_REVIEW:
        raise InvalidStateError(
            f"case {case_id} is {row['status']}; review requires PENDING_HUMAN_REVIEW"
        )
    reviewed_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO reviews (case_id, decision, rationale, analyst_id, reviewed_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (case_id, str(payload.decision), payload.rationale, actor.subject_id, reviewed_at),
    )
    conn.execute(
        "UPDATE cases SET status = ? WHERE case_id = ?",
        (str(CaseStatus.REVIEWED), case_id),
    )
    audit.record_event(
        conn,
        case_id,
        actor,
        "reviewed",
        {"decision": str(payload.decision), "rationale": payload.rationale},
    )
    conn.commit()
    return ReviewOut(
        case_id=case_id,
        decision=payload.decision,
        rationale=payload.rationale,
        analyst_id=actor.subject_id,
        reviewed_at=reviewed_at,
        status=CaseStatus.REVIEWED,
    )
