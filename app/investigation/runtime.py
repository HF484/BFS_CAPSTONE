"""The runtime interface every agent framework must implement.

The service layer (and therefore the API, and later Google ADK) only ever
talks to this interface. A runtime executes the investigation up to the
human-review gate, persists its own resumable state, and completes when
resumed with a validated analyst decision.
"""

import sqlite3
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.auth import Actor
from app.genai.base import GenAIModel
from app.investigation.models import InvestigationResult, ReviewResumePayload
from app.investigation.trace import TraceRecorder
from app.services.reconciliation import EvidenceRegistry


@dataclass
class InvestigationDeps:
    """Everything a runtime needs beyond the case itself. Passed per
    invocation so tests can inject outages (broken tool, dead model).

    model: the shared GenAIModel used for intake and the deterministic
    narrative. agent_llm: an agent-framework model instance (e.g. an ADK
    BaseLlm) injected by tests; None means resolve from the environment.
    """

    conn: sqlite3.Connection
    actor: Actor
    model: GenAIModel | None
    registry: EvidenceRegistry
    agent_llm: Any | None = None
    trace: TraceRecorder = field(default_factory=TraceRecorder)


@dataclass
class RuntimeStartOutcome:
    run_id: str
    result: InvestigationResult  # status AWAITING_HUMAN_REVIEW or COMPARISON
    interrupt_payload: dict
    trace: list[dict] = field(default_factory=list)


class InvestigationRuntime(Protocol):
    runtime_name: str  # persisted on the result, e.g. "langgraph"

    def start(
        self,
        run_id: str,
        case: dict,
        deps: InvestigationDeps,
        *,
        review_gate: bool = True,
    ) -> RuntimeStartOutcome:
        """Execute the investigation up to the human-review gate.

        Must tolerate tool/model outages: unavailable evidence or models
        degrade the report but never skip the human-review gate.

        review_gate=False is comparison mode: the run stops after report
        assembly (result status COMPARISON) with no pause, no interrupt
        and no review channel -- used only by the compare endpoint, never
        by the official investigation flow."""
        ...

    def resume(
        self, run_id: str, decision: ReviewResumePayload, deps: InvestigationDeps
    ) -> InvestigationResult:
        """Complete a paused investigation with a validated analyst
        decision. Must not repeat earlier side effects (evidence access
        audits, intake records)."""
        ...
