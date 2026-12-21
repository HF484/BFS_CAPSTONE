"""LLM-written report narrative with hard citation validation.

The model only writes prose. Any identifier-like token it emits must be a
real evidence ID from this investigation (or the case/transaction ID);
anything else -- invented or hallucinated -- invalidates the draft and a
deterministic template narrative is used instead. The model can never
influence priority, route, verdicts, or review requirements.
"""

import re

from app.genai.base import GenAIModel, ModelStatus
from app.investigation.models import InvestigationIndicators
from app.schemas import PolicyCitation, ReconciliationCheck

_ID_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Za-z0-9]+)+\b")

NARRATIVE_SYSTEM = """You write one short narrative paragraph for a bank
dispute analyst. State only what the evidence summary says. You may cite
ONLY the evidence identifiers listed as allowed. Never invent identifiers,
never give a fraud verdict, never mention refunds or account actions."""


def template_narrative(
    case: dict,
    checks: list[ReconciliationCheck],
    indicators: InvestigationIndicators,
    priority: str,
    route: str,
) -> str:
    """Deterministic fallback narrative -- always safe, never hallucinated."""
    found = sum(1 for c in checks if c.evidence)
    parts = [
        f"Case {case['case_id']} ({case['allegation_type']}): "
        f"{len(checks)} checks evaluated across all four evidence sources, "
        f"{found} with evidence attached.",
        f"Location mismatch indicator: {indicators.location_mismatch}.",
    ]
    if indicators.device_recognition:
        parts.append(f"Device recognition: {indicators.device_recognition}.")
    if indicators.auth_state:
        parts.append(f"Authentication state: {indicators.auth_state}.")
    parts.append(
        f"Review priority {priority}, routed to {route}. "
        "Human review is required."
    )
    return " ".join(parts)


def _invalid_citations(text: str, allowed_ids: set[str]) -> list[str]:
    return sorted({t for t in _ID_TOKEN_RE.findall(text) if t not in allowed_ids})


def write_narrative(
    model: GenAIModel | None,
    case: dict,
    checks: list[ReconciliationCheck],
    indicators: InvestigationIndicators,
    priority: str,
    route: str,
    evidence_ids: list[str],
    policy_citations: list[PolicyCitation],
) -> tuple[str, list[str]]:
    """Returns (narrative, warnings). Falls back to the deterministic
    template whenever the model is unavailable or cites an identifier
    that does not exist in this investigation's evidence."""
    warnings: list[str] = []
    fallback = template_narrative(case, checks, indicators, priority, route)

    if model is None:
        return fallback, ["narrative_model_unavailable"]

    allowed = set(evidence_ids) | {case["case_id"], case["transaction_id"]}
    summary_lines = [
        f"case_id: {case['case_id']}",
        f"allegation: {case['allegation_type']}",
        f"priority: {priority}", f"route: {route}",
        f"location_mismatch: {indicators.location_mismatch}",
        f"device_recognition: {indicators.device_recognition}",
        f"auth_state: {indicators.auth_state}",
        "checks:",
    ]
    for c in checks:
        summary_lines.append(
            f"- {c.claim_checked}: {c.verdict} (sources: {', '.join(c.source_ids) or 'none'})"
        )
    summary_lines.append("allowed identifiers: " + ", ".join(sorted(allowed)))
    prompt = "\n".join(summary_lines) + "\nWrite the narrative paragraph."

    result = model.generate(prompt, system=NARRATIVE_SYSTEM)
    if result.status != ModelStatus.OK or not result.text:
        warnings.append("narrative_model_unavailable")
        return fallback, warnings

    draft = result.text.strip()
    # JSON-shaped output (e.g. an extraction-mode model echoing structured
    # data) is not a narrative; reject it along with empty/oversized drafts.
    if not draft or len(draft) > 4000 or draft.startswith("{"):
        warnings.append("narrative_rejected_invalid_shape")
        return fallback, warnings

    invalid = _invalid_citations(draft, allowed)
    if invalid:
        warnings.append(
            "narrative_citation_invalid: " + ", ".join(invalid)
        )
        return fallback, warnings

    return draft, warnings
