"""Reconciliation behaviour: all four sources, location mismatch, missing
authentication, no matching policy, and a source outage."""

import sqlite3

from tests.conftest import ANALYST, CUSTOMER_2


def _check(report, claim):
    return next(c for c in report["checks"] if c["claim_checked"] == claim)


def test_all_four_sources_present(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    source_ids = {sid for c in report["checks"] for sid in c["source_ids"]}
    assert "TXN-98765" in source_ids       # transaction source
    assert "DEV-UNKNOWN-77" in source_ids  # device source
    assert "CUST-1024" in source_ids       # customer-history source
    assert "POL-UNAUTH-001-C1" in source_ids  # policy source


def test_location_mismatch_flag_and_contradicts(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    assert report["location_mismatch"] is True
    loc = _check(report, "customer-reported location matches the transaction location")
    assert loc["verdict"] == "CONTRADICTS"
    assert loc["evidence"]["location"] == "Mumbai"


def test_location_supports_when_matching(client):
    report = client.get(
        "/cases/BFS-FRD-1002/reconciliation", headers=ANALYST
    ).json()
    assert report["location_mismatch"] is False
    assert (
        _check(report, "customer-reported location matches the transaction location")[
            "verdict"
        ]
        == "SUPPORTS"
    )


def test_missing_authentication_supports_customer(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    auth = _check(report, "the transaction was authenticated by the customer")
    assert auth["verdict"] == "SUPPORTS"
    assert auth["evidence"]["auth_confirmed"] is False
    dev = _check(report, "the device used was recognized by the bank")
    assert dev["verdict"] == "SUPPORTS"
    assert dev["evidence"]["recognized"] is False


def test_policy_citation_included(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    pol = _check(report, "a banking policy covers this allegation type")
    assert pol["verdict"] == "SUPPORTS"
    assert pol["policy"]["doc_id"] == "POL-UNAUTH-001"
    assert pol["policy"]["version"] == "1.2"


def test_no_matching_policy_is_missing_not_invented(client):
    resp = client.post(
        "/cases",
        json={
            "transaction_id": "TXN-55002",
            "complaint_text": "please look into this matter urgently",
            "allegation_type": "duplicate",
            "customer_reported_location": "Pune",
        },
        headers=CUSTOMER_2,
    )
    case_id = resp.json()["case_id"]
    report = client.get(f"/cases/{case_id}/reconciliation", headers=ANALYST).json()
    pol = _check(report, "a banking policy covers this allegation type")
    assert pol["verdict"] == "MISSING"
    assert pol["policy"] is None
    assert pol["evidence"] is None


def test_missing_evidence_case(client):
    # BFS-FRD-1003 has no device or history records seeded.
    report = client.get(
        "/cases/BFS-FRD-1003/reconciliation", headers=ANALYST
    ).json()
    auth = _check(report, "the transaction was authenticated by the customer")
    assert auth["verdict"] == "MISSING"
    hist = _check(report, "customer dispute and confirmation history is on record")
    assert hist["verdict"] == "MISSING"


def test_duplicate_allegation_checks_second_txn(client):
    report = client.get(
        "/cases/BFS-FRD-1002/reconciliation", headers=ANALYST
    ).json()
    dup = _check(report, "a second identical transaction supports the duplicate claim")
    assert dup["verdict"] == "SUPPORTS"
    assert "TXN-55002" in dup["source_ids"]
    # Device claims are not applicable to a duplicate-billing complaint.
    assert (
        _check(report, "the transaction was authenticated by the customer")["verdict"]
        == "NOT_APPLICABLE"
    )


def test_one_source_down_reports_unavailable(db_conn):
    from app.auth import Actor
    from app.evidence import (
        CustomerHistoryTool,
        EvidenceResult,
        PolicyLookupTool,
        TransactionEvidenceTool,
    )
    from app.schemas import EvidenceStatus
    from app.services.reconciliation import EvidenceRegistry, reconcile

    class DownDeviceTool:
        name = "device"

        def fetch(self, conn, case):
            return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)

    registry = EvidenceRegistry(
        tools=(
            TransactionEvidenceTool(),
            DownDeviceTool(),
            CustomerHistoryTool(),
            PolicyLookupTool(),
        )
    )
    case = db_conn.execute(
        "SELECT * FROM cases WHERE case_id = 'BFS-FRD-1001'"
    ).fetchone()
    actor = Actor(role="analyst", subject_id="ANALYST-001")
    report = reconcile(db_conn, actor, case, registry=registry)

    auth = _check(
        report.model_dump(), "the transaction was authenticated by the customer"
    )
    assert auth["verdict"] == "UNAVAILABLE"
    # Other sources are unaffected.
    txn = _check(report.model_dump(), "the disputed transaction exists in bank records")
    assert txn["verdict"] == "SUPPORTS"


def test_tool_exception_means_unavailable(db_conn):
    from app.auth import Actor
    from app.evidence import (
        CustomerHistoryTool,
        DeviceEvidenceTool,
        PolicyLookupTool,
        TransactionEvidenceTool,
    )
    from app.services.reconciliation import EvidenceRegistry, reconcile

    class ExplodingHistoryTool:
        name = "customer_history"

        def fetch(self, conn, case):
            raise sqlite3.OperationalError("database is locked")

    registry = EvidenceRegistry(
        tools=(
            TransactionEvidenceTool(),
            DeviceEvidenceTool(),
            ExplodingHistoryTool(),
            PolicyLookupTool(),
        )
    )
    case = db_conn.execute(
        "SELECT * FROM cases WHERE case_id = 'BFS-FRD-1001'"
    ).fetchone()
    actor = Actor(role="analyst", subject_id="ANALYST-001")
    report = reconcile(db_conn, actor, case, registry=registry)
    hist = _check(
        report.model_dump(),
        "customer dispute and confirmation history is on record",
    )
    assert hist["verdict"] == "UNAVAILABLE"
