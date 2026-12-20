"""Append-only audit trail: events recorded, order preserved, and
UPDATE/DELETE blocked at the database level."""

import sqlite3

import pytest

from tests.conftest import ANALYST, CUSTOMER


def test_case_creation_is_audited(client):
    resp = client.post(
        "/cases",
        json={
            "transaction_id": "TXN-98765",
            "complaint_text": "card payment I never made",
            "allegation_type": "unauthorized",
            "customer_reported_location": "Bengaluru",
        },
        headers=CUSTOMER,
    )
    case_id = resp.json()["case_id"]
    events = client.get(f"/cases/{case_id}/audit", headers=ANALYST).json()
    assert [e["action"] for e in events] == ["case_created"]
    assert events[0]["actor_id"] == "CUST-1024"
    assert events[0]["actor_role"] == "customer"
    assert events[0]["detail"]["transaction_id"] == "TXN-98765"


def test_reconciliation_audits_each_source_and_run(client):
    client.get("/cases/BFS-FRD-1001/reconciliation", headers=ANALYST)
    events = client.get("/cases/BFS-FRD-1001/audit", headers=ANALYST).json()
    actions = [e["action"] for e in events]
    assert actions.count("evidence_accessed") == 4
    tools = {e["detail"]["tool"] for e in events if e["action"] == "evidence_accessed"}
    assert tools == {"transaction", "device", "customer_history", "policy"}
    assert actions[-1] == "reconciliation_run"


def test_duplicate_case_audits_extra_lookup(client):
    client.get("/cases/BFS-FRD-1002/reconciliation", headers=ANALYST)
    events = client.get("/cases/BFS-FRD-1002/audit", headers=ANALYST).json()
    tools = [e["detail"]["tool"] for e in events if e["action"] == "evidence_accessed"]
    assert "transaction:duplicates" in tools


def test_submit_and_review_are_audited(client):
    client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    client.post(
        "/cases/BFS-FRD-1001/review",
        json={"decision": "approve", "rationale": "evidence supports escalation"},
        headers=ANALYST,
    )
    events = client.get("/cases/BFS-FRD-1001/audit", headers=ANALYST).json()
    actions = [e["action"] for e in events]
    assert "submitted_for_review" in actions
    assert actions[-1] == "reviewed"
    assert events[-1]["actor_id"] == "ANALYST-001"
    assert events[-1]["detail"]["decision"] == "approve"


def test_audit_rejects_update(db_conn):
    db_conn.execute(
        "INSERT INTO audit_events VALUES "
        "(NULL, '2026-01-01T00:00:00Z', 'BFS-FRD-1001', 'A', 'analyst', "
        "'case_created', '{}')"
    )
    db_conn.commit()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db_conn.execute(
            "UPDATE audit_events SET action = 'tampered' WHERE case_id = 'BFS-FRD-1001'"
        )


def test_audit_rejects_delete(db_conn):
    db_conn.execute(
        "INSERT INTO audit_events VALUES "
        "(NULL, '2026-01-01T00:00:00Z', 'BFS-FRD-1001', 'A', 'analyst', "
        "'case_created', '{}')"
    )
    db_conn.commit()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db_conn.execute("DELETE FROM audit_events")


def test_audit_events_monotonically_ordered(client):
    client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    client.get("/cases/BFS-FRD-1001/reconciliation", headers=ANALYST)
    events = client.get("/cases/BFS-FRD-1001/audit", headers=ANALYST).json()
    ids = [e["id"] for e in events]
    assert ids == sorted(ids)
