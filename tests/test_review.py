"""Review flow rules: state machine, analyst identity, timestamps."""

from tests.conftest import ANALYST, CUSTOMER


def test_review_requires_pending_state(client):
    resp = client.post(
        "/cases/BFS-FRD-1001/review",
        json={"decision": "approve", "rationale": "looks fine"},
        headers=ANALYST,
    )
    assert resp.status_code == 409


def test_submit_moves_open_to_pending(client):
    resp = client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    assert resp.status_code == 200
    assert resp.json()["status"] == "PENDING_HUMAN_REVIEW"


def test_submit_twice_is_conflict(client):
    client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    resp = client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    assert resp.status_code == 409


def test_review_records_analyst_and_timestamp(client):
    client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    resp = client.post(
        "/cases/BFS-FRD-1001/review",
        json={"decision": "approve", "rationale": "evidence consistent"},
        headers=ANALYST,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "REVIEWED"
    assert body["decision"] == "approve"
    assert body["analyst_id"] == "ANALYST-001"  # identity from token, not body
    assert body["reviewed_at"]

    case = client.get("/cases/BFS-FRD-1001", headers=ANALYST).json()
    assert case["status"] == "REVIEWED"


def test_review_reject_also_allowed(client):
    client.post("/cases/BFS-FRD-1002/submit-for-review", headers=ANALYST)
    resp = client.post(
        "/cases/BFS-FRD-1002/review",
        json={"decision": "reject", "rationale": "insufficient detail"},
        headers=ANALYST,
    )
    assert resp.status_code == 200
    assert resp.json()["decision"] == "reject"


def test_review_after_reviewed_is_conflict(client):
    client.post("/cases/BFS-FRD-1003/submit-for-review", headers=ANALYST)
    client.post(
        "/cases/BFS-FRD-1003/review",
        json={"decision": "reject", "rationale": "duplicate filing"},
        headers=ANALYST,
    )
    resp = client.post(
        "/cases/BFS-FRD-1003/review",
        json={"decision": "approve", "rationale": "second opinion"},
        headers=ANALYST,
    )
    assert resp.status_code == 409


def test_review_missing_case_404(client):
    resp = client.post(
        "/cases/BFS-FRD-9999/review",
        json={"decision": "approve", "rationale": "r"},
        headers=ANALYST,
    )
    assert resp.status_code == 404


def test_review_has_no_fraud_or_refund_side_effects(client):
    """The review surface only stores a routing decision: the case row keeps
    its fields, and there is no refund/freeze/verdict field anywhere."""
    client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    client.post(
        "/cases/BFS-FRD-1001/review",
        json={"decision": "approve", "rationale": "escalate to ops"},
        headers=ANALYST,
    )
    case = client.get("/cases/BFS-FRD-1001", headers=CUSTOMER).json()
    assert set(case.keys()) == {
        "case_id",
        "customer_id",
        "transaction_id",
        "complaint_text",
        "allegation_type",
        "customer_reported_location",
        "status",
        "created_at",
    }
