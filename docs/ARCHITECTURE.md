# Architecture

FinTrust Dispute AI is a decision-support API for bank fraud-dispute
investigations. It reconciles a customer complaint against four
read-only evidence sources, applies deterministic priority/route rules,
requires mandatory human review, and records everything in an audit
log. It never issues refunds, freezes funds, or decides fraud.

All data is synthetic (see `app/services/seed.py`).

## Layers

```
presentation   ui/app.py (Streamlit console)  ·  scripts/run_demo.sh
api            app/main.py (FastAPI routes, auth deps)
genai          app/genai/ (model abstraction: fake / Gemini)
services       app/services/ (cases, intake, reconciliation, audit, seed)
evidence       app/evidence/ (transaction, device, history, policy tools)
orchestration  app/investigation/ (runtimes, rules, pipeline, trace)
review/audit   app/services/cases.py review flow · app/services/audit.py
```

- **Presentation** — `ui/` calls the HTTP API only; never touches the
  database. Two token roles: analyst pages vs customer pages.
- **API** — thin FastAPI routes (`app/main.py`); all logic lives in
  services so non-HTTP callers can reuse it.
- **GenAI** — `app/genai/` abstracts the model (`FakeGenAIModel` for
  tests/offline, `GeminiGenAIModel` for live). Used for complaint-intake
  extraction, policy-embedding retrieval, and narrative drafting.
- **Orchestration** — `app/investigation/` implements the shared
  `InvestigationRuntime` interface twice: LangGraph (`langgraph_runtime.py`)
  and Google ADK (`adk_runtime.py`, coordinator + six specialists).
  Deterministic rules (`rules.py`) and report assembly (`pipeline.py`)
  are shared — the LLM never influences priority, route, or verdicts.
- **Agent/evidence** — `app/evidence/` tools are read-only fetchers over
  SQLite; every fetch is audited (`evidence_accessed`).
- **Review/audit** — the only path to `COMPLETED` is an analyst
  approve/reject through `POST /cases/{id}/review`; every state change
  writes an `audit_events` row.

## Workflow (8 steps)

1. **Complaint intake** — deterministic extraction of allegation
   category + bounded facts via the GenAI layer (`ensure_intake`);
   always runs before any agent, records `intake_version`, flags
   `prompt_injection_suspected`.
2. **Transaction evidence** — fetch the disputed transaction record.
3. **Device evidence** — fetch device-recognition record.
4. **Risk indicators + customer history** — history check (+ duplicate
   transaction lookup for duplicate allegations).
5. **Banking policy retrieval** — RAG/keyword search over seeded policy
   chunks; query built from structured intake, never raw complaint
   text; category mismatches are flagged.
6. **Report & recommendation** — deterministic verdicts, priority
   reasons, route, and a validated narrative (structured JSON,
   citation-checked, template fallback).
7. **Human review gate** — the run pauses (`langgraph_interrupt` /
   `adk_tool_confirmation`); no result is final without an analyst
   decision.
8. **Resume & completion** — `POST /cases/{id}/review` records the
   decision; the paused run resumes exactly once, writes
   `investigation_completed`, case → `REVIEWED`.

## Technology stack

| Component | Version |
|---|---|
| Python | 3.12 |
| FastAPI | 0.168.3 |
| uvicorn | 0.58.0 |
| Pydantic | 2.14.4 |
| SQLite (stdlib `sqlite3`) | — |
| LangGraph | 1.3.3 (`langgraph-checkpoint-sqlite` 3.2.0) |
| Google ADK | 2.16.1 (`google-adk[db]`, `google-genai` 3.9.0) |
| Streamlit | 1.68.0 |
| httpx2 | 2.18.1 |
| pytest | 9.2.0 |

Model settings come from `.env` (`GENAI_BACKEND`, `GENAI_TEXT_MODEL`,
`GENAI_EMBED_MODEL`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`,
`POLICY_SEARCH_METHOD`, `POLICY_RAG_THRESHOLD`).
