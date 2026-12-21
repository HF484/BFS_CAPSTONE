"""Deterministic review-priority and routing rules.

These rules are documented in README.md and shared by every runtime
(LangGraph, ADK). They are pure functions of the evaluated checks and
indicators -- the LLM never influences priority or route.

Rules, evaluated in order; the first matching tier wins:

HIGH if ANY of:
  R1. the transaction location differs from the customer-reported location
  R2. any check verdict is CONTRADICTS (evidence against the statement)
  R3. any evidence source was UNAVAILABLE during the investigation
  R4. the transaction device is unrecognized
  R5. authentication failed or was never confirmed

MEDIUM if ANY of (and no HIGH trigger fired):
  R6. any evidence is MISSING (a source produced no record)

LOW otherwise.

Route: HIGH -> EXPEDITED_HUMAN_REVIEW, otherwise STANDARD_HUMAN_REVIEW.
Human review is always required regardless of priority or route.
"""

from app.investigation.models import InvestigationIndicators
from app.schemas import CheckVerdict, ReconciliationCheck

_RULE_TEXT = {
    "R1": "transaction location differs from customer-reported location",
    "R2": "evidence contradicts the customer's statement",
    "R3": "an evidence source was unavailable during the investigation",
    "R4": "transaction device is unrecognized",
    "R5": "authentication failed or was never confirmed",
    "R6": "evidence is missing for part of the complaint",
}


def compute_priority(
    checks: list[ReconciliationCheck],
    indicators: InvestigationIndicators,
) -> tuple[str, list[str], str]:
    """Returns (priority, reasons, recommended_route)."""
    reasons: list[str] = []

    if indicators.location_mismatch:
        reasons.append(f"R1: {_RULE_TEXT['R1']}")
    if any(c.verdict == CheckVerdict.CONTRADICTS for c in checks):
        reasons.append(f"R2: {_RULE_TEXT['R2']}")
    if any(c.verdict == CheckVerdict.UNAVAILABLE for c in checks):
        reasons.append(f"R3: {_RULE_TEXT['R3']}")
    if indicators.device_recognition == "unrecognized":
        reasons.append(f"R4: {_RULE_TEXT['R4']}")
    if indicators.auth_state in ("failed", "not_confirmed"):
        reasons.append(f"R5: {_RULE_TEXT['R5']}")

    if reasons:
        return "HIGH", reasons, "EXPEDITED_HUMAN_REVIEW"

    if any(c.verdict == CheckVerdict.MISSING for c in checks):
        reasons.append(f"R6: {_RULE_TEXT['R6']}")
        return "MEDIUM", reasons, "STANDARD_HUMAN_REVIEW"

    return "LOW", ["no risk indicators triggered"], "STANDARD_HUMAN_REVIEW"
