# FinTrust Dispute AI — Foundation

A bank fraud and dispute investigation assistant. This phase is the service
foundation only: FastAPI + Pydantic + SQLite, synthetic data, no LLM,
LangGraph, Google ADK, or UI. Business logic lives in `app/services/` and
`app/evidence/` so future agent frameworks can reuse it directly.

## Layout

```
app/
  main.py            FastAPI app — thin routes only
  config.py          env config (FINTRUST_TOKENS, FINTRUST_DB_PATH)
  auth.py            demo bearer auth, customer/analyst roles
  schemas.py         Pydantic models + enums
  db.py              SQLite DDL + append-only audit triggers
  services/          cases, reconciliation, audit, seed (framework-agnostic)
  evidence/          four read-only evidence tools + PolicyProvider interface
tests/               pytest suite
requirements.txt     pinned dependencies
pytest.ini
.env.example         demo token config
graph.mmd            Mermaid workflow diagram
```

## Setup

```bash
python3 -m venv .venv        # already present in this repo
.venv/bin/pip install -r requirements.txt
cp .env.example .env         # demo tokens
.venv/bin/uvicorn app.main:app --reload
```

Tests:

```bash
.venv/bin/pytest
```

The database (`fintrust.db` by default) is created and seeded on startup or
via `.venv/bin/python -m app.services.seed`.

## Auth (demo only)

`Authorization: Bearer <token>`. Tokens come from the `FINTRUST_TOKENS`
environment variable — a JSON map of token → `{"role", "id"}` (see
`.env.example`). Roles:

- **customer** — `POST /cases`, `GET /cases/{id}` (own cases only; foreign
  IDs return 404 so existence is not leaked)
- **analyst** — everything customers cannot do:
  `GET /cases/{id}/reconciliation`, `GET /cases/{id}/audit`,
  `POST /cases/{id}/submit-for-review`, `POST /cases/{id}/review`

Missing/invalid token → 401; right token wrong role → 403.

## Endpoints

| Method | Path | Role | Notes |
|---|---|---|---|
| POST | `/cases` | customer | body: `transaction_id`, `complaint_text`, `allegation_type` (`unauthorized`\|`duplicate`\|`suspicious`), `customer_reported_location` |
| GET | `/cases/{id}` | customer/analyst | customer sees own cases only |
| GET | `/cases/{id}/reconciliation` | analyst | runs all four evidence tools, writes audit events |
| GET | `/cases/{id}/audit` | analyst | append-only event list for the case |
| POST | `/cases/{id}/submit-for-review` | analyst | OPEN → PENDING_HUMAN_REVIEW (else 409) |
| POST | `/cases/{id}/review` | analyst | `{decision: approve\|reject, rationale}`; only from PENDING_HUMAN_REVIEW; records analyst id + timestamp → REVIEWED |

Review is a **routing decision only** — the service never refunds, freezes
funds, or determines fraud.

## Evidence tools (read-only)

Each tool returns `FOUND`, `NOT_FOUND`, or `UNAVAILABLE` with the source
record IDs it used. Missing data is reported, never guessed; policies come
only from the seeded `policies` table, never generated at runtime.

| Tool | Returns |
|---|---|
| transaction | amount, currency, channel, merchant/beneficiary, timestamp, status, location |
| device | recognition state (`recognized`/`unrecognized`/`unknown`), authentication state (`confirmed`/`failed`/`not_confirmed`/`unknown`), auth method, timestamps |
| customer_history | prior disputes, verified confirmations, IDs of transactions the customer has verified |
| policy | doc_id, version, section, chunk_id, passage (keyword lookup via `PolicyProvider` — a RAG implementation can replace it) |

## Reconciliation

`GET /cases/{id}/reconciliation` checks the complaint against **all four**
sources. Every `claim_checked` is phrased as the customer's statement
(e.g. "Customer says they did not make this payment: device recognition")
so the verdict reads correctly. Each check returns `claim_checked`,
`verdict`, `evidence`, `source_ids`, and the governing `policy` citation:

- `SUPPORTS` — evidence is consistent with the customer's statement
- `CONTRADICTS` — evidence runs against the statement
- `INFORMATIONAL` — evidence was found but neither supports nor
  contradicts the statement
- `MISSING` — the source was reachable but had no record (or the
  evidence state is unknown / a needed field is blank)
- `UNAVAILABLE` — the source could not be read
- `NOT_APPLICABLE` — the claim does not apply to this allegation type

Verdicts describe the **consistency of the customer's statement** — not a
fraud determination. `location_mismatch` is reported as a separate
top-level indicator.

Check semantics:

| Check | SUPPORTS | CONTRADICTS | INFORMATIONAL | MISSING |
|---|---|---|---|---|
| transaction record | — | — | record found | not found |
| transaction location | — | — | both locations present | either side blank or txn missing |
| device recognition (non-duplicate) | unrecognized | recognized | — | unknown / no record |
| authentication (non-duplicate) | explicitly failed | confirmed | — | not confirmed / unknown / no record |
| history | — | customer previously confirmed this txn | other history exists | no history record |
| duplicate transaction | second identical txn found | — | — | none found |
| governing policy | — | — | policy matched + cited | no policy match |

Device and authentication checks are `NOT_APPLICABLE` for duplicate
allegations; the duplicate check is `NOT_APPLICABLE` otherwise.

## Audit

`audit_events` records: `case_created`, `evidence_accessed` (per tool),
`reconciliation_run`, `submitted_for_review`, `reviewed`. SQLite triggers
`RAISE(ABORT)` on any UPDATE or DELETE, so the trail is append-only at the
database level.

## Synthetic data (all values made up)

**Tokens** (see `.env.example`): `cust-token-1024` → CUST-1024,
`cust-token-2048` → CUST-2048, `cust-token-3072` → CUST-3072,
`analyst-token-001` → ANALYST-001.

**Cases**

| Case | Customer | Txn | Allegation | Reported location | Status |
|---|---|---|---|---|---|
| BFS-FRD-1001 | CUST-1024 | TXN-98765 | unauthorized | Bengaluru | OPEN |
| BFS-FRD-1002 | CUST-2048 | TXN-55001 | duplicate | Pune | OPEN |
| BFS-FRD-1003 | CUST-3072 | TXN-77009 | suspicious | Delhi | OPEN |

**Transactions**

| Txn | Customer | Amount | Currency | Channel | Merchant/Beneficiary | Location | Timestamp | Status |
|---|---|---|---|---|---|---|---|---|
| TXN-98765 | CUST-1024 | 45,000.00 | INR | online_card | Skyline Electronics Mumbai | Mumbai | 2026-12-14T19:42:11+05:30 | settled |
| TXN-55001 | CUST-2048 | 1,299.00 | INR | upi | GreenGrocers Pune | Pune | 2026-12-15T09:14:02+05:30 | settled |
| TXN-55002 | CUST-2048 | 1,299.00 | INR | upi | GreenGrocers Pune | Pune | 2026-12-15T09:16:47+05:30 | settled |
| TXN-77009 | CUST-3072 | 8,750.00 | INR | netbanking | Beneficiary R. Patel | Delhi | 2026-12-16T22:03:55+05:30 | settled |

**Devices**

| Device | Customer | Txn | Recognition | Auth state | Method | Last login |
|---|---|---|---|---|---|---|
| DEV-UNKNOWN-77 | CUST-1024 | TXN-98765 | unrecognized | not_confirmed | otp | 2026-12-14T19:40:02+05:30 |
| DEV-KNOWN-11 | CUST-2048 | — (registered device) | recognized | confirmed | device_biometric | 2026-12-15T09:10:31+05:30 |

CUST-3072 intentionally has **no** device or history records (missing-evidence
case).

**Customer history**

| Customer | Prior disputes | Verified confirmations | Confirmed txns |
|---|---|---|---|
| CUST-1024 | 1 (BFS-FRD-0999) | 2 | TXN-88001, TXN-88002 |
| CUST-2048 | 0 | 1 | TXN-77001 |

Confirmed-txn IDs are fictional historical transactions the customer
previously verified as legitimate — none of them is a disputed txn.

**Policies**

| Doc | Chunk | Version | Section | Title |
|---|---|---|---|---|
| POL-UNAUTH-001 | POL-UNAUTH-001-C1 | 1.2 | 3.1 | Unauthorized Payment Handling |
| POL-DUP-002 | POL-DUP-002-C1 | 1.0 | 4.2 | Duplicate Payment Handling |
| POL-SUSP-003 | POL-SUSP-003-C1 | 2.1 | 5.1 | Suspicious Transfer Handling |
| POL-AUTH-004 | POL-AUTH-004-C1 | 1.4 | 2.3 | Missing Authentication |
| POL-HR-005 | POL-HR-005-C1 | 1.0 | 6.0 | Human Review Routing |

## Notes

- BFS-FRD-1001 is the headline scenario: ₹45,000 online card payment,
  customer reports Bengaluru, transaction recorded in Mumbai, device
  `DEV-UNKNOWN-77` unrecognized, authentication **not confirmed** →
  `location_mismatch: true`, device `SUPPORTS`, authentication `MISSING`.
- Case IDs for customer-created cases continue from `BFS-FRD-1004`.
- `FINTRUST_DB_PATH` overrides the DB location (tests use temp files).
