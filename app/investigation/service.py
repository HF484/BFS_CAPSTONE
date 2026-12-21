"""Investigation orchestration: storage, audit and review wiring.

This is the only layer that writes investigation rows and audit events.
The runtimes compute and checkpoint; the service persists exactly once,
so resuming a paused run can never duplicate audit events.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from app.auth import Actor
from app.genai.base import GenAIModel
from app.genai.factory import ModelConfigError, get_model
from app.investigation.langgraph_runtime import LangGraphRuntime
from app.investigation.models import InvestigationResult, ReviewResumePayload
from app.investigation.runtime import InvestigationDeps, InvestigationRuntime
from app.services import audit, cases
from app.services.reconciliation import EvidenceRegistry


class InvestigationError(RuntimeError):
    pass


class InvestigationConflictError(RuntimeError):
    pass


class InvestigationNotFoundError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _runtime_for(name: str) -> InvestigationRuntime:
    if name == "langgraph":
        return LangGraphRuntime()
    raise InvestigationError(f"unknown investigation runtime: {name!r}")


def _resolve_model() -> GenAIModel | None:
    """A misconfigured model degrades the investigation (intake and
    narrative marked unavailable) but never blocks it -- human review
    is always required anyway."""
    try:
        return get_model()
    except ModelConfigError:
        return None


def _deps(
    conn: sqlite3.Connection,
    actor: Actor,
    model: GenAIModel | None,
    registry: EvidenceRegistry | None,
) -> InvestigationDeps:
    return InvestigationDeps(
        conn=conn,
        actor=actor,
        model=model,
        registry=registry or EvidenceRegistry(),
    )


def start_investigation(
    conn: sqlite3.Connection,
    actor: Actor,
    case: sqlite3.Row,
    runtime_name: str,
    model: GenAIModel | None = None,
    registry: EvidenceRegistry | None = None,
    model_injected: bool = False,
) -> tuple[InvestigationResult, dict]:
    """Run a new investigation up to the human-review gate.

    The case is moved to PENDING_HUMAN_REVIEW through the existing audited
    submit path, so the review endpoint remains the single decision gate."""
    if case["status"] == "REVIEWED":
        raise InvestigationConflictError(
            f"case {case['case_id']} is already REVIEWED"
        )
    existing = conn.execute(
        "SELECT run_id FROM investigations "
        "WHERE case_id = ? AND status = 'AWAITING_HUMAN_REVIEW'",
        (case["case_id"],),
    ).fetchone()
    if existing:
        raise InvestigationConflictError(
            f"case {case['case_id']} already has an investigation awaiting "
            f"human review: {existing['run_id']}"
        )

    runtime = _runtime_for(runtime_name)
    resolved = model if model_injected else _resolve_model()
    deps = _deps(conn, actor, resolved, registry)
    run_id = f"INV-{uuid.uuid4().hex[:12]}"

    case_dict = {k: case[k] for k in case.keys()}
    audit.record_event(
        conn, case["case_id"], actor, "investigation_started",
        {"run_id": run_id, "runtime": runtime.runtime_name,
         "backend": resolved.backend if resolved else "unavailable"},
    )
    conn.commit()

    outcome = runtime.start(run_id, case_dict, deps)
    conn.commit()  # evidence-access audits written inside graph nodes

    conn.execute(
        """
        INSERT INTO investigations
            (run_id, case_id, runtime, status, result_json, created_at)
        VALUES (?, ?, ?, 'AWAITING_HUMAN_REVIEW', ?, ?)
        """,
        (
            run_id,
            case["case_id"],
            runtime.runtime_name,
            outcome.result.model_dump_json(),
            outcome.result.created_at,
        ),
    )

    # Move the case to the review queue through the existing audited path;
    # already-pending cases stay where they are.
    if case["status"] == "OPEN":
        cases.submit_for_review(conn, actor, case["case_id"])
    conn.commit()
    return outcome.result, outcome.interrupt_payload


def get_investigation(
    conn: sqlite3.Connection, run_id: str
) -> tuple[sqlite3.Row, InvestigationResult | None]:
    row = conn.execute(
        "SELECT * FROM investigations WHERE run_id = ?", (run_id,)
    ).fetchone()
    if row is None:
        raise InvestigationNotFoundError(run_id)
    result = (
        InvestigationResult(**json.loads(row["result_json"]))
        if row["result_json"]
        else None
    )
    return row, result


def awaiting_investigation_for_case(
    conn: sqlite3.Connection, case_id: str
) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM investigations "
        "WHERE case_id = ? AND status = 'AWAITING_HUMAN_REVIEW'",
        (case_id,),
    ).fetchone()


def resume_after_review(
    conn: sqlite3.Connection,
    actor: Actor,
    case_id: str,
    payload: ReviewResumePayload,
    model: GenAIModel | None = None,
    registry: EvidenceRegistry | None = None,
    model_injected: bool = False,
) -> None:
    """Resume the case's paused investigation with a decision built
    exclusively from the validated review record. Called only after the
    existing review rules have accepted the review -- complaint text and
    model output can never reach this path."""
    row = awaiting_investigation_for_case(conn, case_id)
    if row is None:
        return
    runtime = _runtime_for(row["runtime"])
    resolved = model if model_injected else _resolve_model()
    deps = _deps(conn, actor, resolved, registry)
    try:
        final = runtime.resume(row["run_id"], payload, deps)
    except Exception:
        audit.record_event(
            conn, case_id, actor, "investigation_resume_failed",
            {"run_id": row["run_id"]},
        )
        conn.commit()
        return
    conn.execute(
        """
        UPDATE investigations
        SET status = 'COMPLETED', result_json = ?, completed_at = ?
        WHERE run_id = ?
        """,
        (final.model_dump_json(), final.completed_at, row["run_id"]),
    )
    audit.record_event(
        conn, case_id, actor, "investigation_completed",
        {"run_id": row["run_id"], "decision": payload.decision,
         "runtime": row["runtime"]},
    )
    conn.commit()
