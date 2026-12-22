# Framework comparison: LangGraph vs ADK

Both runtimes implement the same `InvestigationRuntime` interface and
share all business logic — evidence tools, intake, deterministic
priority/route rules (`rules.py`), report assembly (`pipeline.py`) and
the `InvestigationResult` schema. Only orchestration differs.

Numbers below are from live runs with real Gemini
(`gemini-3.8-flash` + `gemini-embedding-001`) on BFS-FRD-1001,
regenerated 2026-12-22 after the ADK coordinator+specialist refactor —
see `docs/evidence/`.

## Head-to-head (BFS-FRD-1001)

| | LangGraph | ADK |
|---|---|---|
| Priority / route | HIGH (R1,R4,R5) → EXPEDITED_HUMAN_REVIEW | **identical** |
| Policy cited | POL-UNAUTH-001-C1 | **identical** |
| Four-source verdicts | INFORMATIONAL / SUPPORTS / INFORMATIONAL / INFORMATIONAL (+ auth MISSING, dup N/A) | **identical** |
| `location_mismatch` | true | true |
| Narrative | accepted, 0 warnings | accepted, 0 warnings |
| Status | AWAITING_HUMAN_REVIEW (`langgraph_interrupt`) | AWAITING_HUMAN_REVIEW (`adk_tool_confirmation`) |
| Steps | 6 | 10 (6 specialist activations + intake/report/gate bookkeeping) |
| Tool calls | 4 (one per evidence source) | 6 (4 evidence + `get_intake_result` + `get_evidence_summary`) |
| Model calls | 2 (intake + narrative) | ~19–21 (coordinator transfers + specialist turns + intake + narrative) |
| Wall latency | ~14–15 s | ~125–262 s |

**Business results are identical on every dimension** — same verdicts,
indicators, citations, priority, route, narrative acceptance, and the
same mandatory pause. The runtimes differ only in mechanism.

## Why the metrics differ

- **LangGraph is a deterministic graph**: evidence fetches are direct
  node calls; the model is only used for intake extraction and the
  narrative → exactly 2 model calls.
- **ADK is agentic**: the coordinator LLM decides each
  `transfer_to_agent`, and each specialist LLM drives its own tool
  calls and return transfer. Real Gemini does not batch across agents,
  so the six-component structure costs ~17–19 agent round-trips.
  (Earlier, pre-refactor artifacts showed Gemini batching all four
  evidence calls into one response inside a single agent — 4 model
  calls total; the specialist structure trades that efficiency for
  explicit per-component agents.)
- ADK adds two read-only helper tools (`get_intake_result`,
  `get_evidence_summary`) the specialists call — counted in
  `tool_calls` but not evidence fetches (audits stay at 4).

## Trade-offs

| | LangGraph | ADK |
|---|---|---|
| Latency/cost | low, predictable | high — one LLM turn per handoff |
| Structure | fixed linear pipeline | coordinator + named specialist agents (rubric-friendly, extensible) |
| Pause/resume | graph `interrupt()` + sqlite checkpointer | native tool confirmation + `DatabaseSessionService` |
| Determinism | fully deterministic orchestration | model chooses transfer order (instruction-pinned; backfill guarantees evidence completeness regardless) |
| Failure modes | node failure → run fails | agent/model outage → `degraded_no_pause` fallback, review still mandatory |

**Verdict**: identical outcomes; LangGraph wins on latency and
predictability, ADK wins on agent-structure expressiveness. Both are
production-viable for this workload; the shared interface makes the
choice per-deployment.
