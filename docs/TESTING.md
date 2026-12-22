# Testing

**174 tests**, all offline by default — `tests/conftest.py` forces
`GENAI_BACKEND=fake`, `POLICY_SEARCH_METHOD=keyword`, strips Gemini
credentials, and points persistence at temp paths. No test touches the
network or real `.env` secrets.

## Run them

```bash
.venv/bin/python -m pytest            # everything (~40s)
.venv/bin/python -m pytest -q tests/test_investigation_adk.py   # one file
```

## Scenario coverage

| File | What it proves |
|---|---|
| `test_access_control.py` | 401/403 role enforcement on every endpoint class |
| `test_audit.py` | audit events written for case/intake/evidence/review actions |
| `test_compare.py` | `GET /cases` index + audit, `GET /cases/mine` scoping, `POST /cases/{id}/compare` runs both runtimes with `status=COMPARISON`, **case status and review state provably untouched** |
| `test_intake.py` | intake extraction, versioning, validation flags, differences, injection flag |
| `test_investigation.py` | LangGraph e2e, pause→review→resume, idempotent resume, priority rules, narrative accept/reject paths |
| `test_investigation_adk.py` | **parametrized parity vs LangGraph** (same scenarios, identical business results) + ADK-specific: tool-confirmation pause, restart resume, evidence backfill, reprompt→degraded, agent outage, runtime idempotence, session-DB file, no-event-loop API test, trace `model_call` == real round-trips |
| `test_policy_query.py` | retrieval query built from structured intake (never complaint text), category preference, cross-category `category_match=false` flag, injection phrase cannot steer retrieval |
| `test_policy_rag.py` | RAG provider: citation+score, threshold abstention, gibberish abstention, model outage→UNAVAILABLE, embedding cache, Gemini one-text-per-request |
| `test_reconciliation.py` | four-source checks, verdict semantics, location mismatch, device/auth states, duplicate lookup, policy found/missing-not-invented, outages |
| `test_review.py` | review endpoint validation, rationale required, case status transitions |
| `test_ui_client.py` | Streamlit API client via `httpx2.MockTransport`: request shapes, analyst vs customer tokens, all `ApiError` kinds, tokens never in messages |
| `test_validation.py` | request-schema 422s (bad allegation, bad decision, missing fields) |

## Live (non-hermetic) verification

`scripts/generate_evidence.py` runs real-Gemini investigations against
throwaway DBs and writes `docs/evidence/*.json` — used for the framework
comparison artifacts, not part of `pytest`.
