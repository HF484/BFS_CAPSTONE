"""Request-validation behaviour."""

from tests.conftest import ANALYST, CUSTOMER


def test_create_case_missing_fields_422(client):
    resp = client.post(
        "/cases", json={"complaint_text": "x"}, headers=CUSTOMER
    )
    assert resp.status_code == 422


def test_create_case_bad_allegation_422(client):
    resp = client.post(
        "/cases",
        json={
            "transaction_id": "TXN-1",
            "complaint_text": "something happened",
            "allegation_type": "fraud",
            "customer_reported_location": "Pune",
        },
        headers=CUSTOMER,
    )
    assert resp.status_code == 422


def test_create_case_blank_fields_422(client):
    resp = client.post(
        "/cases",
        json={
            "transaction_id": "",
            "complaint_text": "",
            "allegation_type": "unauthorized",
            "customer_reported_location": "",
        },
        headers=CUSTOMER,
    )
    assert resp.status_code == 422


def test_review_requires_non_empty_rationale(client):
    client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    resp = client.post(
        "/cases/BFS-FRD-1001/review",
        json={"decision": "approve", "rationale": ""},
        headers=ANALYST,
    )
    assert resp.status_code == 422


def test_review_bad_decision_422(client):
    client.post("/cases/BFS-FRD-1001/submit-for-review", headers=ANALYST)
    resp = client.post(
        "/cases/BFS-FRD-1001/review",
        json={"decision": "maybe", "rationale": "unsure"},
        headers=ANALYST,
    )
    assert resp.status_code == 422
