# Agents

Two orchestration runtimes implement the same six workflow components.
Business logic (evidence tools, verdict rules, report assembly) is
shared — only the control flow differs.

## The six components

| # | Component | LangGraph node | ADK specialist agent | Inputs | Outputs |
|---|---|---|---|---|---|
| 1 | Complaint Intake | `complaint_intake` | `complaint_intake` | case row (complaint text, allegation, reported location) | `intake_version`, `injection_suspected`, intake record in `intake_results` |
| 2 | Transaction and Device Evidence | `transaction_device_evidence` | `transaction_device_evidence` | case row | serialized `EvidenceResult` for transaction + device |
| 3 | Risk Indicator and Customer History | `risk_and_history` | `risk_indicator_customer_history` | case row (+ allegation for duplicate lookup) | history `EvidenceResult` (+ duplicate `EvidenceResult` for duplicate cases) |
| 4 | Banking Policy Retrieval | `policy_retrieval` | `banking_policy_retrieval` | case row + latest intake record | policy `EvidenceResult` (citation, score, `category_match`) |
| 5 | Reporting and Recommendation | `report_recommendation` | `reporting_recommendation` | all evidence results + intake version | `InvestigationResult` (checks, indicators, priority, route, narrative) |
| 6 | Human Review and Compliance | `human_review` | `human_review_compliance` | report + analyst decision | pause/resume; `status=COMPLETED`, decision recorded |

## LangGraph (`app/investigation/langgraph_runtime.py`)

A compiled `StateGraph` over typed `InvestigationState`:

```
complaint_intake → transaction_device_evidence → risk_and_history
→ policy_retrieval → report_recommendation → human_review → END
```

- Intake runs deterministically inside the first node via
  `pipeline.ensure_intake` (shared model, `model_injected` aware).
- Evidence nodes call `fetch_tool` / `fetch_duplicate_evidence`
  (`app/services/reconciliation.py`) — audited once per source.
- `report_recommendation` calls `pipeline.build_result` →
  `evaluate_checks` (`app/services/reconciliation.py`) +
  `rules.py` priority/route + `narrative.py` structured narrative.
- `human_review` calls `interrupt()` first; an analyst decision via
  `POST /cases/{id}/review` resumes the checkpointed graph.
- Checkpoints: `langgraph-checkpoint-sqlite` at
  `FINTRUST_CHECKPOINT_DB_PATH`.

## Google ADK (`app/investigation/adk_runtime.py`)

`LlmAgent` coordinator `investigation_coordinator` with six
`LlmAgent` sub-agents (the table above). The coordinator transfers to
each specialist in order via ADK's auto-injected `transfer_to_agent`
tool; specialists return control the same way. Specialists may transfer
only to the parent (`disallow_transfer_to_peers=True`).

- Deterministic intake still runs **before** the agent tree
  (`pipeline.ensure_intake`); the `complaint_intake` specialist reads the
  stored record via `get_intake_result`.
- Evidence tools are thin `FunctionTool` wrappers over the same
  `fetch_tool` — results land in session state as `evidence_<source>`.
- Any source the agents never call is backfilled deterministically
  (`"backfilled": true` in the trace) so results match LangGraph.
- `human_review_compliance` holds `request_human_review` gated by
  `require_confirmation` → `adk_request_confirmation` pause; an analyst
  decision resumes it. One reprompt, then `degraded_no_pause` fallback —
  review can never be skipped.
- Sessions: `DatabaseSessionService` (SQLite,
  `FINTRUST_ADK_SESSION_DB_PATH`), `session_id == run_id`.
- Model resolution per agent: injected `deps.agent_llm` →
  `InvestigationFakeLlm` (`GENAI_BACKEND=fake`) → ADK `Gemini`
  (`GENAI_TEXT_MODEL`). Every round-trip is traced via `_TracedAgentLlm`.

## Shared pieces (both runtimes)

- `app/investigation/pipeline.py` — `ensure_intake`, `build_result`
- `app/investigation/rules.py` — HIGH/MEDIUM/LOW + route (R1–R6)
- `app/investigation/narrative.py` — structured-JSON narrative + fallback
- `app/investigation/trace.py` — uniform `{seq, kind, name,
  recorded_at, latency_ms, detail}` events (`step`, `tool_call`,
  `model_call`)
- `app/investigation/runtime.py` — `InvestigationRuntime` interface,
  `InvestigationDeps`
- `app/investigation/service.py` — start/resume/compare orchestration,
  persistence, audits
