"""LLM-written report narrative with hard citation validation.

The model is asked for structured JSON matching a fixed schema:
{"narrative": string, "cited_evidence_ids": [string]}. The draft is
accepted only when:

- the output parses and validates against the Pydantic schema
- every cited ID exists in this investigation's evidence IDs
- every identifier mentioned in the narrative text is itself cited

Anything else -- invalid shape, invented citations, uncited identifiers
-- falls back to the deterministic template narrative with a warning.
The model can never influence priority, route, verdicts, or review
requirements.
"""

import json
import re

from pydantic import BaseModel, Field

from app.genai.base import GenAIModel, ModelStatus
from app.investigation.models import InvestigationIndicators
from app.schemas import PolicyCitation, ReconciliationCheck

_ID_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Za-z0-9]+)+\b")


class NarrativeOutput(BaseModel):
    narrative: str = Field(min_length=1, max_length=4000)
    cited_evidence_ids: list[str] = Field(default_factory=list)


NARRATIVE_SYSTEM = """You write one short narrative paragraph for a bank
dispute analyst, as structured JSON. Output ONLY a JSON object of exactly
this shape:
  {"narrative": string, "cited_evidence_ids": [string]}
Rules:
- "narrative" is one plain prose paragraph stating only what the evidence
  summary says. No markdown, no nesting, no extra keys.
- Only identifiers from the allowed identifiers list may appear anywhere
  in the narrative text. Refer to the case as "the case" -- never write
  the case ID.
- Every identifier you mention in the narrative MUST also be listed in
  "cited_evidence_ids".
- "cited_evidence_ids" may only contain identifiers from the allowed list.
- Never invent identifiers, never give a fraud verdict, never mention
  refunds or account actions."""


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


def _parse_output(text: str) -> NarrativeOutput | None:
    """Parse and schema-validate the model output. One light repair:
    extract the outer {...} span (e.g. from fenced output)."""
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        try:
            return NarrativeOutput.model_validate(obj)
        except Exception:
            continue
    return None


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
    template whenever the model is unavailable, the output is not valid
    schema-conformant JSON, a cited ID does not exist in the evidence, or
    the narrative mentions an identifier it does not cite."""
    warnings: list[str] = []
    fallback = template_narrative(case, checks, indicators, priority, route)

    if model is None:
        return fallback, ["narrative_model_unavailable"]

    allowed = sorted(set(evidence_ids))
    summary_lines = [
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
    summary_lines.append("allowed identifiers: " + ", ".join(allowed))
    prompt = "\n".join(summary_lines) + "\nWrite the narrative JSON object."

    result = model.generate(prompt, system=NARRATIVE_SYSTEM)
    if result.status != ModelStatus.OK or not result.text:
        warnings.append("narrative_model_unavailable")
        return fallback, warnings

    output = _parse_output(result.text.strip())
    if output is None:
        warnings.append("narrative_rejected_invalid_shape")
        return fallback, warnings

    allowed_set = set(allowed)
    unknown_cited = sorted(set(output.cited_evidence_ids) - allowed_set)
    if unknown_cited:
        warnings.append(
            "narrative_citation_invalid: " + ", ".join(unknown_cited)
        )
        return fallback, warnings

    mentioned = set(_ID_TOKEN_RE.findall(output.narrative))
    uncited = sorted(mentioned - set(output.cited_evidence_ids))
    if uncited:
        warnings.append(
            "narrative_uncited_identifier: " + ", ".join(uncited)
        )
        return fallback, warnings

    return output.narrative.strip(), warnings
