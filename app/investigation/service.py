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
from app.investigation.models import (
    ComparisonOut,
    InvestigationResult,
    ReviewResumePayload,
    RuntimeComparison,
)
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
    if name == "adk":
        from app.investigation.adk_runtime import AdkRuntime
        return AdkRuntime()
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
    agent_llm=None,
) -> InvestigationDeps:
    return InvestigationDeps(
        conn=conn,
        actor=actor,
        model=model,
        registry=registry or EvidenceRegistry(),
        agent_llm=agent_llm,
    )


def start_investigation(
    conn: sqlite3.Connection,
    actor: Actor,
    case: sqlite3.Row,
    runtime_name: str,
    model: GenAIModel | None = None,
    registry: EvidenceRegistry | None = None,
    model_injected: bool = False,
    agent_llm=None,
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
    deps = _deps(conn, actor, resolved, registry, agent_llm)
    run_id = f"INV-{uuid.uuid4().hex[:12]}"

    case_dict = {k: case[k] for k in case.keys()}
    audit.record_event(
        conn, case["case_id"], actor, "investigation_started",
        {"run_id": run_id, "runtime": runtime.runtime_name,
         "backend": resolved.backend if resolved else "unavailable"},
    )
    conn.commit()

    outcome = runtime.start(run_id, case_dict, deps)
    conn.commit()  # evidence-access audits written inside the run

    conn.execute(
        """
        INSERT INTO investigations
            (run_id, case_id, runtime, status, result_json, trace_json,
             created_at)
        VALUES (?, ?, ?, 'AWAITING_HUMAN_REVIEW', ?, ?, ?)
        """,
        (
            run_id,
            case["case_id"],
            runtime.runtime_name,
            outcome.result.model_dump_json(),
            json.dumps(outcome.trace),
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


def latest_review(conn: sqlite3.Connection, case_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM reviews WHERE case_id = ? ORDER BY id DESC LIMIT 1",
        (case_id,),
    ).fetchone()


def _payload_from_review(review: sqlite3.Row) -> ReviewResumePayload:
    """The resume input is rebuilt exclusively from the stored review
    record -- never from client input, complaint text or model output."""
    return ReviewResumePayload(
        decision=review["decision"],
        analyst_id=review["analyst_id"],
        rationale=review["rationale"],
        reviewed_at=review["reviewed_at"],
    )


def _complete_investigation(
    conn: sqlite3.Connection,
    actor: Actor,
    inv_row: sqlite3.Row,
    payload: ReviewResumePayload,
    model: GenAIModel | None,
    registry: EvidenceRegistry | None,
    model_injected: bool,
    agent_llm=None,
) -> bool:
    """Drive the runtime to completion and persist exactly once. Returns
    True when the investigation is COMPLETED afterwards. The status guard
    plus the atomic commit make retries safe: either the update, the audit
    event and the commit all happen, or none of them do."""
    runtime = _runtime_for(inv_row["runtime"])
    resolved = model if model_injected else _resolve_model()
    deps = _deps(conn, actor, resolved, registry, agent_llm)
    try:
        final = runtime.resume(inv_row["run_id"], payload, deps)
    except Exception:
        audit.record_event(
            conn, inv_row["case_id"], actor, "investigation_resume_failed",
            {"run_id": inv_row["run_id"]},
        )
        conn.commit()
        return False
    # Merge resume-side trace events onto the stored start-side trace.
    trace = json.loads(inv_row["trace_json"] or "[]")
    for event in deps.trace.events:
        event = dict(event)
        event["seq"] = len(trace) + 1
        trace.append(event)
    conn.execute(
        """
        UPDATE investigations
        SET status = 'COMPLETED', result_json = ?, completed_at = ?,
            trace_json = ?
        WHERE run_id = ? AND status = 'AWAITING_HUMAN_REVIEW'
        """,
        (final.model_dump_json(), final.completed_at, json.dumps(trace),
         inv_row["run_id"]),
    )
    if conn.execute("SELECT changes()").fetchone()[0] == 0:
        # The WHERE-status guard matched nothing: a concurrent retry
        # already completed this run. Write nothing more.
        conn.rollback()
        return True
    audit.record_event(
        conn, inv_row["case_id"], actor, "investigation_completed",
        {"run_id": inv_row["run_id"], "decision": payload.decision,
         "runtime": inv_row["runtime"]},
    )
    conn.commit()
    return True


def resume_after_review(
    conn: sqlite3.Connection,
    actor: Actor,
    case_id: str,
    payload: ReviewResumePayload,
    model: GenAIModel | None = None,
    registry: EvidenceRegistry | None = None,
    model_injected: bool = False,
    agent_llm=None,
) -> None:
    """Resume the case's paused investigation with a decision built
    exclusively from the validated review record. Called only after the
    existing review rules have accepted the review -- complaint text and
    model output can never reach this path."""
    row = awaiting_investigation_for_case(conn, case_id)
    if row is None:
        return
    _complete_investigation(
        conn, actor, row, payload, model, registry, model_injected, agent_llm
    )


def compare_investigations(
    conn: sqlite3.Connection,
    actor: Actor,
    case: sqlite3.Row,
    model: GenAIModel | None = None,
    registry: EvidenceRegistry | None = None,
    model_injected: bool = False,
    agent_llm=None,
) -> ComparisonOut:
    """Run both runtimes on the same case in comparison mode (no
    human-review gate): no case status change, no interrupt, no review
    record, no investigations row. The official investigation and review
    flow is untouched -- compare is read-only analysis. Evidence access
    stays audited per fetch (one evidence_accessed event per source per
    runtime); one comparison_run event marks the comparison itself."""
    resolved = model if model_injected else _resolve_model()
    case_dict = {k: case[k] for k in case.keys()}
    comparison_id = f"CMP-{uuid.uuid4().hex[:12]}"

    halves: dict[str, RuntimeComparison] = {}
    for name in ("langgraph", "adk"):
        runtime = _runtime_for(name)
        deps = _deps(conn, actor, resolved, registry, agent_llm)
        outcome = runtime.start(
            f"{comparison_id}-{name}", case_dict, deps, review_gate=False
        )
        trace = outcome.trace
        halves[name] = RuntimeComparison(
            runtime=name,
            result=outcome.result,
            steps=sum(1 for e in trace if e["kind"] == "step"),
            tool_calls=sum(1 for e in trace if e["kind"] == "tool_call"),
            model_calls=sum(1 for e in trace if e["kind"] == "model_call"),
            total_latency_ms=round(
                sum(e["latency_ms"] or 0 for e in trace), 2
            ),
            trace=trace,
        )

    created = _now()
    out = ComparisonOut(
        comparison_id=comparison_id,
        case_id=case["case_id"],
        langgraph=halves["langgraph"],
        adk=halves["adk"],
        created_at=created,
    )
    conn.execute(
        "INSERT INTO comparisons (comparison_id, case_id, results_json, "
        "created_at) VALUES (?, ?, ?, ?)",
        (comparison_id, case["case_id"], out.model_dump_json(), created),
    )
    audit.record_event(
        conn, case["case_id"], actor, "comparison_run",
        {"comparison_id": comparison_id,
         "priority_langgraph": halves["langgraph"].result.review_priority,
         "priority_adk": halves["adk"].result.review_priority},
    )
    conn.commit()
    return out


def resume_investigation(
    conn: sqlite3.Connection,
    actor: Actor,
    run_id: str,
    model: GenAIModel | None = None,
    registry: EvidenceRegistry | None = None,
    model_injected: bool = False,
    agent_llm=None,
) -> tuple[sqlite3.Row, InvestigationResult | None, bool]:
    """Idempotent retry entry point used by POST .../resume and by the
    automatic retry on GET. Returns (row, result, attempted).

    - already COMPLETED -> no-op, returns the stored result
    - AWAITING with a stored review -> resumes from that review record
    - AWAITING without a review -> nothing to resume with"""
    row, result = get_investigation(conn, run_id)
    if row["status"] == "COMPLETED":
        return row, result, False
    review = latest_review(conn, row["case_id"])
    if review is None:
        return row, result, False
    _complete_investigation(
        conn, actor, row, _payload_from_review(review),
        model, registry, model_injected, agent_llm,
    )
    row, result = get_investigation(conn, run_id)
    return row, result, True
