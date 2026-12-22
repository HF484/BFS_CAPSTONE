"""Reconciliation behaviour: customer-statement claims, all four sources,
location mismatch, device/auth states, history, policy, outages."""

import sqlite3

from tests.conftest import ANALYST, CUSTOMER_2


def _check(report, suffix):
    """Find the check whose claim ends with ': <suffix>'."""
    return next(
        c for c in report["checks"]
        if c["claim_checked"].endswith(f": {suffix}")
    )


def test_all_four_sources_present(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    source_ids = {sid for c in report["checks"] for sid in c["source_ids"]}
    assert "TXN-98765" in source_ids          # transaction source
    assert "DEV-UNKNOWN-77" in source_ids     # device source
    assert "CUST-1024" in source_ids          # customer-history source
    assert "POL-UNAUTH-001-C1" in source_ids  # policy source


def test_claims_worded_as_customer_statements(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    for c in report["checks"]:
        assert c["claim_checked"].startswith("Customer says")
        assert ": " in c["claim_checked"]


def test_bfs_frd_1001_expected_verdicts(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    # Required assertions for the seeded scenario.
    assert _check(report, "device recognition")["verdict"] == "SUPPORTS"
    assert _check(report, "authentication")["verdict"] == "MISSING"
    assert report["location_mismatch"] is True
    assert _check(report, "transaction location")["verdict"] == "INFORMATIONAL"
    # Evidence detail confirms the states behind the verdicts.
    device = _check(report, "device recognition")["evidence"]
    assert device["recognition"] == "unrecognized"
    assert device["auth_state"] == "not_confirmed"


def test_transaction_record_is_informational(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    assert _check(report, "transaction record")["verdict"] == "INFORMATIONAL"


def test_location_mismatch_flag_separate_from_informational_check(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    loc = _check(report, "transaction location")
    assert loc["verdict"] == "INFORMATIONAL"
    assert loc["evidence"]["location"] == "Mumbai"
    assert report["location_mismatch"] is True


def test_location_match_is_also_informational(client):
    report = client.get(
        "/cases/BFS-FRD-1002/reconciliation", headers=ANALYST
    ).json()
    assert report["location_mismatch"] is False
    assert _check(report, "transaction location")["verdict"] == "INFORMATIONAL"


def test_blank_location_is_missing_not_crash(db_conn):
    """Blank on either side -> MISSING verdict, flag stays False."""
    from app.auth import Actor
    from app.services.reconciliation import reconcile

    for txn_id, case_id, reported in (
        ("TXN-88200", "BFS-FRD-9001", "Mumbai"),  # blank recorded location
        ("TXN-88201", "BFS-FRD-9002", ""),        # blank reported location
    ):
        loc = "" if txn_id == "TXN-88200" else "Pune"
        db_conn.execute(
            "INSERT INTO transactions VALUES (?, 'CUST-1024', 5000, 'INR', "
            "'upi', 'Some Merchant', '2026-12-18T10:00:00+05:30', 'settled', ?)",
            (txn_id, loc),
        )
        db_conn.execute(
            "INSERT INTO cases VALUES (?, 'CUST-1024', ?, 'did not do this', "
            "'unauthorized', ?, 'OPEN', '2026-12-18T10:05:00+00:00')",
            (case_id, txn_id, reported),
        )
    db_conn.commit()

    actor = Actor(role="analyst", subject_id="ANALYST-001")
    for case_id in ("BFS-FRD-9001", "BFS-FRD-9002"):
        case = db_conn.execute(
            "SELECT * FROM cases WHERE case_id = ?", (case_id,)
        ).fetchone()
        report = reconcile(db_conn, actor, case)
        loc = _check(report.model_dump(), "transaction location")
        assert loc["verdict"] == "MISSING"
        assert report.location_mismatch is False


def test_confirmed_auth_and_recognized_device_contradict(client):
    """CUST-2048 files an unauthorized claim; their registered device
    DEV-KNOWN-11 (recognized, auth confirmed) contradicts it."""
    resp = client.post(
        "/cases",
        json={
            "transaction_id": "TXN-55002",
            "complaint_text": "I never made this card payment at all",
            "allegation_type": "unauthorized",
            "customer_reported_location": "Pune",
        },
        headers=CUSTOMER_2,
    )
    case_id = resp.json()["case_id"]
    report = client.get(f"/cases/{case_id}/reconciliation", headers=ANALYST).json()
    assert _check(report, "device recognition")["verdict"] == "CONTRADICTS"
    auth = _check(report, "authentication")
    assert auth["verdict"] == "CONTRADICTS"
    assert auth["evidence"]["auth_state"] == "confirmed"


def test_failed_auth_supports(db_conn):
    """An explicitly *failed* authentication supports the customer's denial."""
    from app.auth import Actor
    from app.services.reconciliation import reconcile

    db_conn.execute(
        "INSERT INTO transactions VALUES ('TXN-88100', 'CUST-1024', 10000, "
        "'INR', 'upi', 'Corner Store', '2026-12-18T10:00:00+05:30', 'settled', "
        "'Bengaluru')"
    )
    db_conn.execute(
        "INSERT INTO devices VALUES ('DEV-FAIL-01', 'CUST-1024', 'TXN-88100', "
        "'unrecognized', 'failed', 'otp', '2026-12-18T09:59:00+05:30', "
        "'2026-12-18T10:00:00+05:30')"
    )
    db_conn.execute(
        "INSERT INTO cases VALUES ('BFS-FRD-9003', 'CUST-1024', 'TXN-88100', "
        "'I did not send this payment', 'unauthorized', 'Bengaluru', 'OPEN', "
        "'2026-12-18T10:05:00+00:00')"
    )
    db_conn.commit()
    case = db_conn.execute(
        "SELECT * FROM cases WHERE case_id = 'BFS-FRD-9003'"
    ).fetchone()
    report = reconcile(
        db_conn, Actor(role="analyst", subject_id="ANALYST-001"), case
    ).model_dump()
    assert _check(report, "device recognition")["verdict"] == "SUPPORTS"
    auth = _check(report, "authentication")
    assert auth["verdict"] == "SUPPORTS"
    assert auth["evidence"]["auth_state"] == "failed"


def test_unknown_device_states_are_missing(db_conn):
    from app.auth import Actor
    from app.services.reconciliation import reconcile

    db_conn.execute(
        "INSERT INTO transactions VALUES ('TXN-88101', 'CUST-1024', 7000, "
        "'INR', 'upi', 'Some Shop', '2026-12-18T11:00:00+05:30', 'settled', "
        "'Bengaluru')"
    )
    db_conn.execute(
        "INSERT INTO devices VALUES ('DEV-MURK-02', 'CUST-1024', 'TXN-88101', "
        "'unknown', 'unknown', NULL, NULL, '2026-12-18T11:00:00+05:30')"
    )
    db_conn.execute(
        "INSERT INTO cases VALUES ('BFS-FRD-9004', 'CUST-1024', 'TXN-88101', "
        "'not mine', 'unauthorized', 'Bengaluru', 'OPEN', "
        "'2026-12-18T11:05:00+00:00')"
    )
    db_conn.commit()
    case = db_conn.execute(
        "SELECT * FROM cases WHERE case_id = 'BFS-FRD-9004'"
    ).fetchone()
    report = reconcile(
        db_conn, Actor(role="analyst", subject_id="ANALYST-001"), case
    ).model_dump()
    assert _check(report, "device recognition")["verdict"] == "MISSING"
    assert _check(report, "authentication")["verdict"] == "MISSING"


def test_history_informational_when_no_confirmation(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    hist = _check(report, "dispute history and prior confirmations")
    assert hist["verdict"] == "INFORMATIONAL"
    assert "TXN-98765" not in hist["evidence"]["confirmed_txn_ids"]


def test_history_confirmed_this_txn_contradicts(db_conn):
    """If the customer previously verified this very transaction, history
    contradicts the 'not mine' statement."""
    from app.auth import Actor
    from app.services.reconciliation import reconcile

    db_conn.execute(
        "UPDATE customer_history SET confirmed_txn_ids = '[\"TXN-98765\"]' "
        "WHERE customer_id = 'CUST-1024'"
    )
    db_conn.commit()
    case = db_conn.execute(
        "SELECT * FROM cases WHERE case_id = 'BFS-FRD-1001'"
    ).fetchone()
    report = reconcile(
        db_conn, Actor(role="analyst", subject_id="ANALYST-001"), case
    ).model_dump()
    assert (
        _check(report, "dispute history and prior confirmations")["verdict"]
        == "CONTRADICTS"
    )


def test_missing_evidence_case(client):
    # BFS-FRD-1003 has no device or history records seeded.
    report = client.get(
        "/cases/BFS-FRD-1003/reconciliation", headers=ANALYST
    ).json()
    assert _check(report, "device recognition")["verdict"] == "MISSING"
    assert _check(report, "authentication")["verdict"] == "MISSING"
    assert (
        _check(report, "dispute history and prior confirmations")["verdict"]
        == "MISSING"
    )


def test_policy_found_is_informational_with_citation(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    pol = _check(report, "governing banking policy")
    assert pol["verdict"] == "INFORMATIONAL"
    assert pol["policy"]["doc_id"] == "POL-UNAUTH-001"
    assert pol["policy"]["version"] == "1.2"
    assert pol["policy"]["chunk_id"] == "POL-UNAUTH-001-C1"


def test_no_matching_policy_is_missing_not_invented(db_conn):
    """When the retriever returns no hits the check is MISSING with only
    retrieval metadata -- no policy text is invented. (The query is
    built from structured intake/case fields, so a stub provider stands
    in for 'nothing matched'.)"""
    from app.auth import Actor
    from app.evidence import (
        CustomerHistoryTool,
        DeviceEvidenceTool,
        PolicyLookupTool,
        TransactionEvidenceTool,
    )
    from app.services.reconciliation import EvidenceRegistry, reconcile

    class _EmptyProvider:
        method = "keyword"
        top_score = None

        def search(self, conn, query):
            return []

    registry = EvidenceRegistry(
        tools=(
            TransactionEvidenceTool(),
            DeviceEvidenceTool(),
            CustomerHistoryTool(),
            PolicyLookupTool(provider=_EmptyProvider()),
        )
    )
    case = db_conn.execute(
        "SELECT * FROM cases WHERE case_id = 'BFS-FRD-1001'"
    ).fetchone()
    report = reconcile(
        db_conn, Actor(role="analyst", subject_id="ANALYST-001"), case,
        registry=registry,
    ).model_dump()
    pol = _check(report, "governing banking policy")
    assert pol["verdict"] == "MISSING"
    assert pol["policy"] is None
    # Nothing was invented; only retrieval metadata is reported.
    assert "doc_id" not in pol["evidence"]
    assert pol["evidence"]["retrieval_method"] == "keyword"


def test_duplicate_allegation_checks_second_txn(client):
    report = client.get(
        "/cases/BFS-FRD-1002/reconciliation", headers=ANALYST
    ).json()
    dup = _check(report, "duplicate transaction")
    assert dup["verdict"] == "SUPPORTS"
    assert "TXN-55002" in dup["source_ids"]
    # Device/auth are not applicable to a duplicate-billing complaint.
    assert _check(report, "device recognition")["verdict"] == "NOT_APPLICABLE"
    assert _check(report, "authentication")["verdict"] == "NOT_APPLICABLE"


def test_duplicate_claim_not_applicable_for_unauthorized(client):
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    assert _check(report, "duplicate transaction")["verdict"] == "NOT_APPLICABLE"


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
    report = reconcile(db_conn, actor, case, registry=registry).model_dump()

    assert _check(report, "authentication")["verdict"] == "UNAVAILABLE"
    assert _check(report, "device recognition")["verdict"] == "UNAVAILABLE"
    # Other sources are unaffected.
    assert _check(report, "transaction record")["verdict"] == "INFORMATIONAL"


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
    report = reconcile(db_conn, actor, case, registry=registry).model_dump()
    assert (
        _check(report, "dispute history and prior confirmations")["verdict"]
        == "UNAVAILABLE"
    )
