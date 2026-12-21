"""Deterministic pipeline steps shared by every investigation runtime.

Intake, verdict evaluation, indicators, priority/route and narrative are
identical business logic for LangGraph and ADK -- the runtimes differ
only in how evidence is gathered and how the human-review pause works.
"""

import sqlite3
from datetime import datetime, timezone

from app.auth import Actor
from app.evidence import EvidenceResult
from app.genai.base import GenAIModel
from app.genai.injection import detect_injection
from app.investigation.models import (
    InvestigationIndicators,
    InvestigationResult,
    collect_evidence_ids,
    verdict_groups,
)
from app.investigation.narrative import write_narrative
from app.investigation.rules import compute_priority
from app.schemas import EvidenceStatus
from app.services import intake as intake_service
from app.services.reconciliation import evaluate_checks


def ensure_intake(
    conn: sqlite3.Connection,
    actor: Actor,
    case: dict,
    model: GenAIModel | None,
) -> tuple[int | None, bool, bool]:
    """Reuse the latest intake record when present, otherwise run the
    extraction. Returns (intake_version, intake_unavailable,
    injection_suspected). A model outage degrades to (None, True, flag)
    -- it never blocks the investigation."""
    injection = detect_injection(case["complaint_text"])
    existing = intake_service.get_intake(conn, case["case_id"])
    if existing is not None:
        return existing.version, False, injection
    try:
        record = intake_service.run_intake(conn, actor, case, model=model)
        return record.version, False, injection
    except Exception:
        return None, True, injection


def build_result(
    run_id: str,
    runtime_name: str,
    case: dict,
    intake_version: int | None,
    backend: str,
    injection_suspected: bool,
    txn: EvidenceResult,
    device: EvidenceResult,
    history: EvidenceResult,
    policy: EvidenceResult,
    dup: EvidenceResult | None,
    model: GenAIModel | None,
) -> InvestigationResult:
    """Assemble the shared InvestigationResult from gathered evidence.
    Pure evaluation: no database access, no audit writes."""
    checks, location_mismatch = evaluate_checks(
        case, txn, device, history, policy, dup
    )

    recognition = auth_state = None
    if device.status == EvidenceStatus.FOUND and device.data:
        recognition = device.data.get("recognition")
        auth_state = device.data.get("auth_state")
    history_confirms = bool(
        history.status == EvidenceStatus.FOUND
        and history.data
        and case["transaction_id"] in (history.data.get("confirmed_txn_ids") or [])
    )
    indicators = InvestigationIndicators(
        location_mismatch=location_mismatch,
        device_recognition=recognition,
        auth_state=auth_state,
        history_confirmation_of_txn=history_confirms,
        prompt_injection_suspected=bool(injection_suspected),
    )

    priority, reasons, route = compute_priority(checks, indicators)
    evidence_ids = collect_evidence_ids(checks)
    citations = [c.policy for c in checks if c.policy]
    unique_citations = list({c.chunk_id: c for c in citations}.values())
    contradictions, missing, unavailable = verdict_groups(checks)

    narrative, warnings = write_narrative(
        model, case, checks, indicators, priority, route,
        evidence_ids, unique_citations,
    )

    return InvestigationResult(
        run_id=run_id,
        case_id=case["case_id"],
        runtime=runtime_name,
        backend=backend,
        intake_version=intake_version,
        checks=checks,
        indicators=indicators,
        contradictions=contradictions,
        missing_evidence=missing,
        unavailable_evidence=unavailable,
        policy_citations=unique_citations,
        evidence_ids=evidence_ids,
        review_priority=priority,
        priority_reasons=reasons,
        recommended_route=route,
        narrative=narrative,
        narrative_warnings=warnings,
        human_review_required=True,
        status="AWAITING_HUMAN_REVIEW",
        created_at=datetime.now(timezone.utc).isoformat(),
    )
