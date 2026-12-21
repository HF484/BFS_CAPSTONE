"""One investigation result schema, shared by all runtimes.

The result is advice for a human analyst: it never carries a fraud
verdict, a refund, or a freeze decision, and human_review_required is
always true.
"""

from typing import Any, Literal

from pydantic import BaseModel

from app.schemas import CheckVerdict, PolicyCitation, ReconciliationCheck


class InvestigationIndicators(BaseModel):
    location_mismatch: bool
    device_recognition: str | None  # recognized | unrecognized | unknown | None
    auth_state: str | None  # confirmed | failed | not_confirmed | unknown | None
    history_confirmation_of_txn: bool
    prompt_injection_suspected: bool


class ReviewResumePayload(BaseModel):
    """The only accepted shape for resuming a paused investigation.
    Built server-side from the stored review record -- never from
    complaint text or model output."""

    decision: Literal["approve", "reject"]
    analyst_id: str
    rationale: str
    reviewed_at: str


class InvestigationResult(BaseModel):
    run_id: str
    case_id: str
    runtime: str  # "langgraph" today, "adk" later
    backend: str  # model backend used: "fake" | "gemini" | "unavailable"
    intake_version: int | None
    checks: list[ReconciliationCheck]
    indicators: InvestigationIndicators
    contradictions: list[str]  # claims whose verdict is CONTRADICTS
    missing_evidence: list[str]  # claims whose verdict is MISSING
    unavailable_evidence: list[str]  # claims whose verdict is UNAVAILABLE
    policy_citations: list[PolicyCitation]
    evidence_ids: list[str]  # every source ID cited anywhere in the report
    review_priority: Literal["HIGH", "MEDIUM", "LOW"]
    priority_reasons: list[str]
    recommended_route: Literal["EXPEDITED_HUMAN_REVIEW", "STANDARD_HUMAN_REVIEW"]
    narrative: str
    narrative_warnings: list[str]
    human_review_required: bool = True
    status: Literal["AWAITING_HUMAN_REVIEW", "COMPLETED", "COMPARISON"]
    decision: dict[str, Any] | None = None  # ReviewResumePayload once reviewed
    created_at: str
    completed_at: str | None = None


class InvestigationCreate(BaseModel):
    runtime: Literal["langgraph", "adk"] = "langgraph"


class RuntimeComparison(BaseModel):
    """One runtime's half of a compare run: the same InvestigationResult
    the gated flow produces, plus metrics derived from its trace."""
    runtime: str
    result: InvestigationResult
    steps: int
    tool_calls: int
    model_calls: int
    total_latency_ms: float
    trace: list[dict[str, Any]] = []


class ComparisonOut(BaseModel):
    """A compare run exercises both runtimes on the same case without the
    human-review gate: no case status change, no review record."""
    comparison_id: str
    case_id: str
    langgraph: RuntimeComparison
    adk: RuntimeComparison
    created_at: str


class InvestigationStartOut(BaseModel):
    run_id: str
    case_id: str
    runtime: str
    status: str
    interrupt: dict[str, Any]
    result: InvestigationResult


class InvestigationOut(BaseModel):
    run_id: str
    case_id: str
    runtime: str
    status: str
    result: InvestigationResult | None
    trace: list[dict[str, Any]] = []
    created_at: str
    completed_at: str | None


def collect_evidence_ids(checks: list[ReconciliationCheck]) -> list[str]:
    ids: list[str] = []
    for check in checks:
        for source_id in check.source_ids:
            if source_id not in ids:
                ids.append(source_id)
    return ids


def verdict_groups(
    checks: list[ReconciliationCheck],
) -> tuple[list[str], list[str], list[str]]:
    """(contradictions, missing, unavailable) claim lists."""
    contradictions = [
        c.claim_checked for c in checks if c.verdict == CheckVerdict.CONTRADICTS
    ]
    missing = [
        c.claim_checked for c in checks if c.verdict == CheckVerdict.MISSING
    ]
    unavailable = [
        c.claim_checked for c in checks if c.verdict == CheckVerdict.UNAVAILABLE
    ]
    return contradictions, missing, unavailable
