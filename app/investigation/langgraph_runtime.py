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

Deterministic business logic (intake, verdicts, priority, narrative)
lives in app.investigation.pipeline and is shared with the ADK runtime.
"""

import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from app.config import get_checkpoint_db_path
from app.evidence import EvidenceResult
from app.investigation.models import (
    InvestigationResult,
    ReviewResumePayload,
)
from app.investigation.pipeline import build_result, ensure_intake
from app.investigation.runtime import (
    InvestigationDeps,
    RuntimeStartOutcome,
)
from app.schemas import AllegationType, EvidenceStatus
from app.services.reconciliation import (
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
    review_gate: bool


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
        trace = deps.trace

        def _traced_step(name, fn):
            def wrapped(state: InvestigationState) -> dict:
                start = time.perf_counter()
                update = fn(state)
                trace.record("step", name, (time.perf_counter() - start) * 1000)
                return update
            return wrapped

        def _traced_tool(tool_name: str, fetcher):
            start = time.perf_counter()
            result = fetcher()
            trace.record(
                "tool_call", tool_name, (time.perf_counter() - start) * 1000,
                {"status": str(result.status), "source_ids": result.source_ids},
            )
            return result

        def complaint_intake(state: InvestigationState) -> dict:
            start = time.perf_counter()
            version, unavailable, injection = ensure_intake(
                conn, actor, state["case"], model
            )
            trace.record("model_call", "intake_extraction",
                         (time.perf_counter() - start) * 1000,
                         detail={"backend": model.backend if model else "none",
                                 "unavailable": unavailable})
            return {
                "intake_version": version,
                "intake_unavailable": unavailable,
                "injection_suspected": injection,
            }

        def transaction_device_evidence(state: InvestigationState) -> dict:
            case = state["case"]
            return {
                "txn": _serialize(_traced_tool(
                    "transaction",
                    lambda: fetch_tool(conn, actor, case, registry, "transaction"),
                )),
                "device": _serialize(_traced_tool(
                    "device",
                    lambda: fetch_tool(conn, actor, case, registry, "device"),
                )),
            }

        def risk_and_history(state: InvestigationState) -> dict:
            case = state["case"]
            update: dict[str, Any] = {
                "history": _serialize(_traced_tool(
                    "customer_history",
                    lambda: fetch_tool(conn, actor, case, registry, "customer_history"),
                )),
                "dup": None,
            }
            if case["allegation_type"] == str(AllegationType.duplicate):
                update["dup"] = _serialize(_traced_tool(
                    "transaction:duplicates",
                    lambda: fetch_duplicate_evidence(conn, actor, case, registry),
                ))
            return update

        def policy_retrieval(state: InvestigationState) -> dict:
            return {
                "policy": _serialize(_traced_tool(
                    "policy",
                    lambda: fetch_tool(conn, actor, state["case"], registry, "policy"),
                ))
            }

        def report_recommendation(state: InvestigationState) -> dict:
            case = state["case"]
            start = time.perf_counter()
            result = build_result(
                run_id=state["run_id"],
                runtime_name=self.runtime_name,
                case=case,
                intake_version=state.get("intake_version"),
                backend=model.backend if model is not None else "unavailable",
                injection_suspected=bool(state.get("injection_suspected")),
                txn=_restore(state.get("txn")),
                device=_restore(state.get("device")),
                history=_restore(state.get("history")),
                policy=_restore(state.get("policy")),
                dup=_restore(state["dup"]) if state.get("dup") else None,
                model=model,
            )
            trace.record("model_call", "narrative",
                         (time.perf_counter() - start) * 1000,
                         detail={"backend": model.backend if model else "none",
                                 "warnings": result.narrative_warnings})
            return {
                "report": result.model_dump(mode="json"),
                "status": "AWAITING_HUMAN_REVIEW",
            }

        def human_review(state: InvestigationState) -> dict:
            # interrupt() is the FIRST statement of the gated path:
            # LangGraph re-executes an interrupted node from its first
            # line on resume, so nothing with side effects may precede
            # it. The node itself writes nothing -- the service layer
            # persists the completed result after the graph finishes,
            # exactly once.
            report = state["report"]
            if not state.get("review_gate", True):
                # comparison mode: no gate, no interrupt, no review record
                trace.record("step", "human_review_skipped_comparison")
                report["status"] = "COMPARISON"
                return {"report": report, "status": "COMPARISON"}
            trace.record("step", "human_review_interrupt")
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
        graph.add_node("complaint_intake", _traced_step("complaint_intake", complaint_intake))
        graph.add_node("transaction_device_evidence",
                       _traced_step("transaction_device_evidence", transaction_device_evidence))
        graph.add_node("risk_and_history",
                       _traced_step("risk_and_history", risk_and_history))
        graph.add_node("policy_retrieval",
                       _traced_step("policy_retrieval", policy_retrieval))
        graph.add_node("report_recommendation",
                       _traced_step("report_recommendation", report_recommendation))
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
        self,
        run_id: str,
        case: dict,
        deps: InvestigationDeps,
        *,
        review_gate: bool = True,
    ) -> RuntimeStartOutcome:
        with SqliteSaver.from_conn_string(get_checkpoint_db_path()) as saver:
            graph = self._build(deps).compile(checkpointer=saver)
            result = graph.invoke(
                {"run_id": run_id, "case": case, "review_gate": review_gate},
                self._config(run_id),
            )
        interrupts = result.get("__interrupt__")
        report = result["report"]
        if not review_gate:
            # comparison mode: the graph ran to END without interrupting
            if interrupts:
                raise RuntimeError(
                    "comparison run unexpectedly reached the review gate"
                )
            report["status"] = "COMPARISON"
            return RuntimeStartOutcome(
                run_id=run_id,
                result=InvestigationResult(**report),
                interrupt_payload={
                    "run_id": run_id, "case_id": case["case_id"],
                    "mechanism": "comparison_no_gate",
                    "human_review_required": True,
                },
                trace=deps.trace.events,
            )
        if not interrupts:
            raise RuntimeError(
                "investigation graph completed without reaching the "
                "human-review gate; this must never happen"
            )
        return RuntimeStartOutcome(
            run_id=run_id,
            result=InvestigationResult(**report),
            interrupt_payload={
                **dict(interrupts[0].value),
                "mechanism": "langgraph_interrupt",
                "paused_at": "human_review",
            },
            trace=deps.trace.events,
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
                deps.trace.record("step", "human_review_resume")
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
