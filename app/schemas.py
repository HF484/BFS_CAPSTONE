"""Pydantic request/response models and shared enums."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AllegationType(StrEnum):
    unauthorized = "unauthorized"
    duplicate = "duplicate"
    suspicious = "suspicious"


class CaseStatus(StrEnum):
    OPEN = "OPEN"
    PENDING_HUMAN_REVIEW = "PENDING_HUMAN_REVIEW"
    REVIEWED = "REVIEWED"


class EvidenceStatus(StrEnum):
    FOUND = "FOUND"
    NOT_FOUND = "NOT_FOUND"
    UNAVAILABLE = "UNAVAILABLE"


class CheckVerdict(StrEnum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    INFORMATIONAL = "INFORMATIONAL"
    MISSING = "MISSING"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ReviewDecision(StrEnum):
    approve = "approve"
    reject = "reject"


class CaseCreate(BaseModel):
    transaction_id: str = Field(min_length=1)
    complaint_text: str = Field(min_length=1)
    allegation_type: AllegationType
    customer_reported_location: str = Field(min_length=1)


class CaseOut(BaseModel):
    case_id: str
    customer_id: str
    transaction_id: str
    complaint_text: str
    allegation_type: AllegationType
    customer_reported_location: str
    status: CaseStatus
    created_at: str


class CaseListItem(BaseModel):
    case_id: str
    allegation_type: AllegationType
    status: CaseStatus
    created_at: str


class PolicyCitation(BaseModel):
    doc_id: str
    version: str
    section: str
    chunk_id: str


class ReconciliationCheck(BaseModel):
    claim_checked: str
    verdict: CheckVerdict
    evidence: dict[str, Any] | None
    source_ids: list[str]
    policy: PolicyCitation | None


class ReconciliationReport(BaseModel):
    case_id: str
    location_mismatch: bool
    checks: list[ReconciliationCheck]
    note: str = (
        "Verdicts describe consistency of the customer's statement with "
        "available evidence. They are not a fraud determination."
    )


class AuditEventOut(BaseModel):
    id: int
    event_at: str
    case_id: str
    actor_id: str
    actor_role: str
    action: str
    detail: dict[str, Any]


class ReviewCreate(BaseModel):
    decision: ReviewDecision
    rationale: str = Field(min_length=1)


class ReviewOut(BaseModel):
    case_id: str
    decision: ReviewDecision
    rationale: str
    analyst_id: str
    reviewed_at: str
    status: CaseStatus


class IntakeFacts(BaseModel):
    amount: float | None = None
    currency: str | None = None
    merchant: str | None = None
    transaction_id: str | None = None
    location: str | None = None
    channel: str | None = None
    incident_time: str | None = None


class FieldDiff(BaseModel):
    field: str
    case_value: str | None
    extracted_value: str | None


class IntakeRecord(BaseModel):
    case_id: str
    version: int
    allegation_category: AllegationType | None
    facts: IntakeFacts
    summary: str
    summary_note: str
    unknown_fields: list[str]
    validation_flags: list[str]
    differences: list[FieldDiff]
    model: str
    backend: str
    created_at: str
