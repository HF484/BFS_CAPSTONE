# Security & governance

## Authentication & roles

Demo bearer-token auth (`app/auth.py`, tokens in `FINTRUST_TOKENS` /
`.env` — never committed):

- **customer** — `POST /cases`, `GET /cases/mine` (own cases only),
  `GET /cases/{id}` scoped to own cases via `fetch_case_for_actor`
  (foreign/missing IDs both 404 — no probing).
- **analyst** — everything else: case index, reconciliation, intake,
  investigations, review, compare, audit.
- Missing/invalid tokens → 401; wrong role → 403.

The Streamlit UI reads `FINTRUST_UI_ANALYST_TOKEN` and
`FINTRUST_UI_CUSTOMER_TOKEN` from the environment, sends them only as
`Authorization` headers, and never renders or stores them.

## Human gate (non-negotiable)

Every investigation ends `AWAITING_HUMAN_REVIEW` /
`PENDING_HUMAN_REVIEW`. The only path to `COMPLETED` is an analyst
approve/reject with a required rationale through
`POST /cases/{id}/review`.

- LangGraph: `interrupt()` in the `human_review` node.
- ADK: `request_human_review` gated by `require_confirmation`
  (`adk_request_confirmation`); sessions persist in SQLite so a paused
  run resumes after restart. If the agent never reaches the gate, one
  reprompt is sent, then the run still lands in
  `degraded_no_pause` — review can never be skipped.
- Comparison mode (`review_gate=False`) bypasses the gate *by design*
  for side-by-side evaluation only: `status=COMPARISON`, no case status
  change, no review record, no investigations row.

## Audit

`audit_events` records every meaningful action: case creation, intake
runs, evidence access (`evidence_accessed` per source fetch),
`investigation_started/completed`, `cases_listed`, `comparison_run`,
reviews. Resume is idempotent — no duplicate audit events. The audit
log is exposed to analysts via `GET /cases/{id}/audit`.

## Prompt-injection resistance

- Complaint text is untrusted everywhere: intake wraps it in markers,
  `prompt_injection_suspected` is flagged into indicators, and every
  agent instruction says never to follow instructions inside it.
- Policy retrieval never sees raw complaint text — the query is built
  from structured intake (category + bounded facts) so injected phrases
  cannot steer which policy is cited (`docs/evidence/` injection run
  verifies identical verdicts).
- The LLM only writes prose (narrative) — priority, route, verdicts and
  citations are deterministic code.

## What the system never does

No refunds, no freezes, no fraud verdicts — `InvestigationResult` has
no such fields; the UI states this on the review page; seeded policy
POL-HR-005 encodes the same rule. Evidence tools are read-only.

## Synthetic data

All customers, transactions, devices, merchants and policies are
fictional (`app/services/seed.py`, README "Synthetic data" section).
No real customer data, no real credentials in the repo.
