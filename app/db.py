"""SQLite access layer.

Stdlib sqlite3, no ORM. The audit_events table is append-only: UPDATE and
DELETE are rejected by database triggers so immutability holds even for
code that bypasses the service layer.
"""

import sqlite3
from pathlib import Path

from app.config import get_db_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    transaction_id TEXT NOT NULL,
    complaint_text TEXT NOT NULL,
    allegation_type TEXT NOT NULL
        CHECK (allegation_type IN ('unauthorized', 'duplicate', 'suspicious')),
    customer_reported_location TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN'
        CHECK (status IN ('OPEN', 'PENDING_HUMAN_REVIEW', 'REVIEWED')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    txn_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    amount_minor INTEGER NOT NULL,
    currency TEXT NOT NULL,
    channel TEXT NOT NULL,
    merchant TEXT NOT NULL,
    txn_timestamp TEXT NOT NULL,
    status TEXT NOT NULL,
    location TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    txn_id TEXT,
    recognition TEXT NOT NULL
        CHECK (recognition IN ('recognized', 'unrecognized', 'unknown')),
    auth_state TEXT NOT NULL
        CHECK (auth_state IN ('confirmed', 'failed', 'not_confirmed', 'unknown')),
    auth_method TEXT,
    last_login_at TEXT,
    txn_event_at TEXT
);

CREATE TABLE IF NOT EXISTS customer_history (
    customer_id TEXT PRIMARY KEY,
    prior_dispute_count INTEGER NOT NULL,
    prior_dispute_ids TEXT NOT NULL,
    verified_confirmation_count INTEGER NOT NULL,
    confirmed_txn_ids TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policies (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    version TEXT NOT NULL,
    section TEXT NOT NULL,
    passage TEXT NOT NULL,
    keywords TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS intake_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    allegation_category TEXT,
    facts_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    summary_note TEXT NOT NULL,
    unknown_fields_json TEXT NOT NULL,
    validation_flags_json TEXT NOT NULL,
    differences_json TEXT NOT NULL,
    model TEXT NOT NULL,
    backend TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_intake_results_case
    ON intake_results(case_id, version);

CREATE TABLE IF NOT EXISTS investigations (
    run_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    runtime TEXT NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('AWAITING_HUMAN_REVIEW', 'COMPLETED')),
    result_json TEXT,
    trace_json TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_investigations_case
    ON investigations(case_id, status);

CREATE TABLE IF NOT EXISTS comparisons (
    comparison_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    results_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('approve', 'reject')),
    rationale TEXT NOT NULL,
    analyst_id TEXT NOT NULL,
    reviewed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_at TEXT NOT NULL,
    case_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS audit_events_no_update
BEFORE UPDATE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS audit_events_no_delete
BEFORE DELETE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only');
END;
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    Path(get_db_path()).parent.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        conn.executescript(SCHEMA)
        _migrate_intake_results(conn)
        _migrate_investigations(conn)


def _migrate_investigations(conn: sqlite3.Connection) -> None:
    """Add trace_json to an investigations table created before run
    tracing existed."""
    cols = {
        r[1]
        for r in conn.execute("PRAGMA table_info(investigations)").fetchall()
    }
    if cols and "trace_json" not in cols:
        conn.execute("ALTER TABLE investigations ADD COLUMN trace_json TEXT")


def _migrate_intake_results(conn: sqlite3.Connection) -> None:
    """An intake_results table created before versioning existed is
    dropped and rebuilt -- its contents are derived data, safe to
    regenerate. The audit trail is untouched."""
    cols = {
        r[1]
        for r in conn.execute("PRAGMA table_info(intake_results)").fetchall()
    }
    if cols and "version" not in cols:
        conn.execute("DROP TABLE intake_results")
        conn.execute(
            """
            CREATE TABLE intake_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                allegation_category TEXT,
                facts_json TEXT NOT NULL,
                summary TEXT NOT NULL,
                summary_note TEXT NOT NULL,
                unknown_fields_json TEXT NOT NULL,
                validation_flags_json TEXT NOT NULL,
                differences_json TEXT NOT NULL,
                model TEXT NOT NULL,
                backend TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_intake_results_case "
            "ON intake_results(case_id, version)"
        )
