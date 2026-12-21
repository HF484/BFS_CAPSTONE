"""LangGraph implementation of the InvestigationRuntime interface.

Graph (linear, explicit typed state):

    complaint_intake -> transaction_device_evidence -> risk_and_history
    -> policy_retrieval -> report_recommendation -> human_review -> END

Checkpointing uses a persistent SQLite checkpointer (thread_id == run_id),
so a paused run resumes correctly after an application restart.

Side-effect discipline:
- evidence access and intake records are written in nodes BEFORE the
  interrupt; those nodes never re-execute once checkpointed past them
- human_review calls interrupt() as its first statement (LangGraph
  re-executes an interrupted node from its first line on resume) and has
  no side effects at all -- the service layer persists the completed
  result after the graph finishes, exactly once
"""

import sqlite3
from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from app.config import get_checkpoint_db_path
from app.evidence import EvidenceResult
from app.genai.injection import detect_injection
from app.investigation.models import (
    InvestigationIndicators,
    InvestigationResult,
    ReviewResumePayload,
    collect_evidence_ids,
    verdict_groups,
)
from app.investigation.narrative import write_narrative
from app.investigation.rules import compute_priority
from app.investigation.runtime import (
    InvestigationDeps,
    RuntimeStartOutcome,
)
from app.schemas import AllegationType, EvidenceStatus
from app.services import intake as intake_service
from app.services.reconciliation import (
    evaluate_checks,
    fetch_duplicate_evidence,
    fetch_tool,
)


class InvestigationState(TypedDict, total=False):
    run_id: str
    case: dict[str, Any]
    intake_version: int | None
    intake_unavailable: bool
    injection_suspected: bool
    txn: dict[str, Any]
    device: dict[str, Any]
    history: dict[str, Any]
    dup: dict[str, Any] | None
    policy: dict[str, Any]
    report: dict[str, Any]
    decision: dict[str, Any]
    status: str


def _serialize(result: EvidenceResult) -> dict[str, Any]:
    return {
        "status": str(result.status),
        "data": result.data,
        "source_ids": list(result.source_ids),
    }


def _restore(data: dict[str, Any] | None) -> EvidenceResult:
    if data is None:
        return EvidenceResult(status=EvidenceStatus.NOT_FOUND)
    return EvidenceResult(
        status=EvidenceStatus(data["status"]),
        data=data["data"],
        source_ids=list(data["source_ids"]),
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LangGraphRuntime:
    runtime_name = "langgraph"

    # -- graph construction --------------------------------------------

    def _build(self, deps: InvestigationDeps):
        conn, actor, model, registry = deps.conn, deps.actor, deps.model, deps.registry

        def complaint_intake(state: InvestigationState) -> dict:
            case = state["case"]
            injection = detect_injection(case["complaint_text"])
            existing = intake_service.get_intake(conn, case["case_id"])
            if existing is not None:
                return {
                    "intake_version": existing.version,
                    "intake_unavailable": False,
                    "injection_suspected": injection,
                }
            try:
                record = intake_service.run_intake(conn, actor, case, model=model)
                return {
                    "intake_version": record.version,
                    "intake_unavailable": False,
                    "injection_suspected": injection,
                }
            except Exception:
                # Model down, invalid output or misconfiguration: the
                # investigation continues -- intake is marked unavailable
                # and human review is still mandatory.
                return {
                    "intake_version": None,
                    "intake_unavailable": True,
                    "injection_suspected": injection,
                }

        def transaction_device_evidence(state: InvestigationState) -> dict:
            case = state["case"]
            return {
                "txn": _serialize(fetch_tool(conn, actor, case, registry, "transaction")),
                "device": _serialize(fetch_tool(conn, actor, case, registry, "device")),
            }

        def risk_and_history(state: InvestigationState) -> dict:
            case = state["case"]
            update: dict[str, Any] = {
                "history": _serialize(
                    fetch_tool(conn, actor, case, registry, "customer_history")
                ),
                "dup": None,
            }
            if case["allegation_type"] == str(AllegationType.duplicate):
                update["dup"] = _serialize(
                    fetch_duplicate_evidence(conn, actor, case, registry)
                )
            return update

        def policy_retrieval(state: InvestigationState) -> dict:
            return {
                "policy": _serialize(
                    fetch_tool(conn, actor, state["case"], registry, "policy")
                )
            }

        def report_recommendation(state: InvestigationState) -> dict:
            case = state["case"]
            txn = _restore(state.get("txn"))
            device = _restore(state.get("device"))
            history = _restore(state.get("history"))
            policy = _restore(state.get("policy"))
            dup = _restore(state["dup"]) if state.get("dup") else None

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
                prompt_injection_suspected=bool(state.get("injection_suspected")),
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

            result = InvestigationResult(
                run_id=state["run_id"],
                case_id=case["case_id"],
                runtime=self.runtime_name,
                backend=model.backend if model is not None else "unavailable",
                intake_version=state.get("intake_version"),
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
                created_at=_now(),
            )
            return {
                "report": result.model_dump(mode="json"),
                "status": "AWAITING_HUMAN_REVIEW",
            }

        def human_review(state: InvestigationState) -> dict:
            # interrupt() is the FIRST statement: LangGraph re-executes an
            # interrupted node from its first line on resume, so nothing
            # with side effects may precede it. The node itself writes
            # nothing -- the service layer persists completion once.
            report = state["report"]
            decision = interrupt(
                {
                    "case_id": state["case"]["case_id"],
                    "run_id": state["run_id"],
                    "review_priority": report["review_priority"],
                    "recommended_route": report["recommended_route"],
                    "human_review_required": True,
                    "message": "Investigation report ready; analyst approve/reject "
                               "decision required via the case review endpoint.",
                },
                response_schema=ReviewResumePayload,
            )
            return {"decision": decision.model_dump(), "status": "COMPLETED"}

        graph = StateGraph(InvestigationState)
        graph.add_node("complaint_intake", complaint_intake)
        graph.add_node("transaction_device_evidence", transaction_device_evidence)
        graph.add_node("risk_and_history", risk_and_history)
        graph.add_node("policy_retrieval", policy_retrieval)
        graph.add_node("report_recommendation", report_recommendation)
        graph.add_node("human_review", human_review)
        graph.add_edge(START, "complaint_intake")
        graph.add_edge("complaint_intake", "transaction_device_evidence")
        graph.add_edge("transaction_device_evidence", "risk_and_history")
        graph.add_edge("risk_and_history", "policy_retrieval")
        graph.add_edge("policy_retrieval", "report_recommendation")
        graph.add_edge("report_recommendation", "human_review")
        graph.add_edge("human_review", END)
        return graph

    @staticmethod
    def _config(run_id: str) -> dict:
        return {"configurable": {"thread_id": run_id}}

    # -- runtime interface ----------------------------------------------

    def start(
        self, run_id: str, case: dict, deps: InvestigationDeps
    ) -> RuntimeStartOutcome:
        with SqliteSaver.from_conn_string(get_checkpoint_db_path()) as saver:
            graph = self._build(deps).compile(checkpointer=saver)
            result = graph.invoke(
                {"run_id": run_id, "case": case}, self._config(run_id)
            )
        interrupts = result.get("__interrupt__")
        if not interrupts:
            raise RuntimeError(
                "investigation graph completed without reaching the "
                "human-review gate; this must never happen"
            )
        report = result["report"]
        return RuntimeStartOutcome(
            run_id=run_id,
            result=InvestigationResult(**report),
            interrupt_payload=dict(interrupts[0].value),
        )

    def resume(
        self, run_id: str, decision: ReviewResumePayload, deps: InvestigationDeps
    ) -> InvestigationResult:
        """Idempotent resume. If a previous attempt already drove the graph
        to completion (but the caller failed before persisting), the final
        state is read back from the checkpoint instead of re-invoking --
        the graph's terminal steps never execute twice."""
        with SqliteSaver.from_conn_string(get_checkpoint_db_path()) as saver:
            graph = self._build(deps).compile(checkpointer=saver)
            config = self._config(run_id)
            snapshot = graph.get_state(config)
            if snapshot is None or not snapshot.values:
                raise RuntimeError(
                    f"no checkpointed investigation state for run {run_id}"
                )
            if snapshot.next:
                # still paused at the human-review gate: really resume
                final = graph.invoke(
                    Command(resume=decision.model_dump()), config
                )
            else:
                # graph already completed: reuse the checkpointed state
                final = snapshot.values
        if "decision" not in final or "report" not in final:
            raise RuntimeError(
                f"checkpointed investigation state for run {run_id} is incomplete"
            )
        report = dict(final["report"])
        report["decision"] = final["decision"]
        report["status"] = "COMPLETED"
        report["completed_at"] = _now()
        return InvestigationResult(**report)
