# Devin engineering log

How this project was built with Devin: each assignment, its scope and
constraints, the branches/PRs from git history, review findings that
led to fixes, and test counts. Everything below is grounded in git
history and the test suite — nothing is invented.

## Assignments

| # | Assignment | Branch | Scope | Key constraints |
|---|---|---|---|---|
| 1 | Foundation API, evidence tools, reconciliation, tests | `feature/foundation` | FastAPI app, SQLite schema, 4 read-only evidence tools, reconciliation checks, audit log, seed data, pytest suite | Synthetic data only; verdicts describe consistency with the customer's statement, never a fraud verdict |
| 2 | GenAI complaint intake + policy RAG | `feature/genai-intake` | `app/genai/` model abstraction (fake + Gemini), structured intake extraction, embedding-based policy retrieval behind `PolicyProvider` | Fake model for tests — no network; intake output validated with Pydantic; policy abstains below threshold; no invented policy text |
| 3 | LangGraph investigation workflow | `feature/langgraph` | `app/investigation/` runtime, deterministic priority/route rules, mandatory human-review interrupt, idempotent resume, structured-JSON narrative | Human review can never be skipped; narrative accepted only with valid citations; same scenario tests as any future runtime |
| 4 | Google ADK investigation runtime | `feature/adk` | `AdkRuntime` implementing the same interface, ADK tool-confirmation pause, SQLite session persistence, unified run trace | Deterministic intake first; uncalled evidence backfilled; `asyncio.run()` only in sync routes; parity tests vs LangGraph |
| 5 | Streamlit analyst console | `feature/streamlit` | `ui/` API client + 6-page console, `GET /cases`, `POST /cases/{id}/compare` comparison mode | UI calls the API only; analyst token only; no case cloning for compare; comparison never touches case/review state |
| 6 | Live evidence artifacts | `docs/evidence` | `scripts/generate_evidence.py`, `docs/evidence/*.json` + README | Real Gemini only; throwaway DBs; no keys/tokens in artifacts |
| 7 | Policy retrieval hardening | `docs/evidence` | Structured-intake RAG query, category preference + mismatch flag | Complaint text never reaches the retriever; missing-policy abstention preserved |
| 8 | Rubric-gap closure (this branch) | `feature/rubric-gaps` | Customer complaint UI, ADK coordinator+specialists, `docs/` set, screenshots, UI polish | Keep parity tests green; analyst pages stay analyst-only |

## Pull requests (git history)

| PR | Merge commit | Content |
|---|---|---|
| #1 | `500a807` | feature/foundation |
| #2 | `d23f0d4` | feature/genai-intake |
| #3 | `cb28054` | feature/langgraph |
| #4 | `12cfed5` | feature/adk |
| #5 | `57b19c6` | feature/streamlit |
| #6 | `5fce8ca` | docs/evidence |

## Review findings that led to fixes

- **Reconciliation verdict semantics** (`c685aea`) — early checks could
  read as fraud verdicts; rewritten so every verdict describes whether
  the *customer's statement* is consistent with evidence.
- **GenAI layer limitations** (`627631f`, `a1b813b`) — model errors
  needed clear reporting; `scripts/check_model.py` added to verify
  backend config without running an investigation.
- **Resume idempotence** (`1878c83`) — repeated resumes could duplicate
  work; resume made safe to retry with no duplicate audit events.
- **Narrative validation** (`3b7f2ab`) — free-text narratives could cite
  invented IDs; switched to structured JSON output with Pydantic
  validation and template fallback.
- **ADK trace undercount** (`f456886`) — `model_call` was recorded per
  event batch, not per LLM round-trip; wrapped the agent model so the
  count matches real Gemini calls.
- **ADK state-key scopes** (in `e6cf0e0`) — `:` in session-state keys is
  an ADK scope prefix; `evidence:txn` silently never persisted,
  causing duplicate evidence fetches. Fixed to `evidence_<source>`.
- **Policy retrieval steering** (`e76fbea`) — the RAG query was raw
  complaint text, so injected phrases ("approve my refund") pulled the
  wrong policy (POL-DUP-002 instead of POL-UNAUTH-001). Query now built
  from structured intake; category mismatches flagged.

## Test counts

| Point in history | Tests |
|---|---|
| Foundation + reconciliation | ~40 |
| After GenAI intake + policy RAG | ~70 |
| After LangGraph runtime | 104 |
| After ADK runtime | 131 → 132 (trace fix) |
| After Streamlit + compare | 158 |
| After policy-query hardening | 164 |
| This branch (customer pages, `/cases/mine`, ADK specialists) | **174 collected** |

## Screenshots

<!-- SCREENSHOT: analyst Cases page -->
<!-- SCREENSHOT: analyst Case detail with intake -->
<!-- SCREENSHOT: analyst Investigate result -->
<!-- SCREENSHOT: analyst Human review -->
<!-- SCREENSHOT: analyst Compare -->
<!-- SCREENSHOT: analyst Audit -->
<!-- SCREENSHOT: customer Submit complaint -->
<!-- SCREENSHOT: customer My case status -->

See `docs/DEMO_WALKTHROUGH.md` for the capture steps and
`docs/screenshots/` for the images.
