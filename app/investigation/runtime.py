"""The runtime interface every agent framework must implement.

The service layer (and therefore the API, and later Google ADK) only ever
talks to this interface. A runtime executes the investigation up to the
human-review gate, persists its own resumable state, and completes when
resumed with a validated analyst decision.
"""

import sqlite3
from dataclasses import dataclass
from typing import Protocol

from app.auth import Actor
from app.genai.base import GenAIModel
from app.investigation.models import InvestigationResult, ReviewResumePayload
from app.services.reconciliation import EvidenceRegistry


@dataclass
class InvestigationDeps:
    """Everything a runtime needs beyond the case itself. Passed per
    invocation so tests can inject outages (broken tool, dead model)."""

    conn: sqlite3.Connection
    actor: Actor
    model: GenAIModel | None
    registry: EvidenceRegistry


@dataclass
class RuntimeStartOutcome:
    run_id: str
    result: InvestigationResult  # status AWAITING_HUMAN_REVIEW
    interrupt_payload: dict


class InvestigationRuntime(Protocol):
    runtime_name: str  # persisted on the result, e.g. "langgraph"

    def start(
        self, run_id: str, case: dict, deps: InvestigationDeps
    ) -> RuntimeStartOutcome:
        """Execute the investigation up to the human-review gate.

        Must tolerate tool/model outages: unavailable evidence or models
        degrade the report but never skip the human-review gate."""
        ...

    def resume(
        self, run_id: str, decision: ReviewResumePayload, deps: InvestigationDeps
    ) -> InvestigationResult:
        """Complete a paused investigation with a validated analyst
        decision. Must not repeat earlier side effects (evidence access
        audits, intake records)."""
        ...
