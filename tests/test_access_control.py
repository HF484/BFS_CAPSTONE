"""Role and token access-control behaviour."""

from tests.conftest import ANALYST, CUSTOMER, CUSTOMER_2


def test_no_token_401(client):
    assert client.get("/cases/BFS-FRD-1001").status_code == 401
    assert client.get("/cases/BFS-FRD-1001/reconciliation").status_code == 401
    assert client.get("/cases/BFS-FRD-1001/audit").status_code == 401
    assert client.post("/cases/BFS-FRD-1001/submit-for-review").status_code == 401
    assert client.post(
        "/cases/BFS-FRD-1001/review",
        json={"decision": "approve", "rationale": "r"},
    ).status_code == 401
    assert client.post("/cases", json={}).status_code == 401


def test_bad_token_401(client):
    headers = {"Authorization": "Bearer nope"}
    assert client.get("/cases/BFS-FRD-1001", headers=headers).status_code == 401


def test_customer_cannot_use_analyst_endpoints(client):
    assert (
        client.get("/cases/BFS-FRD-1001/reconciliation", headers=CUSTOMER).status_code
        == 403
    )
    assert (
        client.get("/cases/BFS-FRD-1001/audit", headers=CUSTOMER).status_code == 403
    )
    assert (
        client.post(
            "/cases/BFS-FRD-1001/submit-for-review", headers=CUSTOMER
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/cases/BFS-FRD-1001/review",
            json={"decision": "approve", "rationale": "r"},
            headers=CUSTOMER,
        ).status_code
        == 403
    )


def test_analyst_cannot_create_case(client):
    resp = client.post(
        "/cases",
        json={
            "transaction_id": "TXN-98765",
            "complaint_text": "analyst filing",
            "allegation_type": "unauthorized",
            "customer_reported_location": "Mumbai",
        },
        headers=ANALYST,
    )
    assert resp.status_code == 403


def test_customer_sees_only_own_cases(client):
    assert client.get("/cases/BFS-FRD-1001", headers=CUSTOMER).status_code == 200
    # CUST-1024 probing another customer's case gets 404, not 403.
    assert client.get("/cases/BFS-FRD-1002", headers=CUSTOMER).status_code == 404
    assert client.get("/cases/BFS-FRD-9999", headers=CUSTOMER).status_code == 404
    assert client.get("/cases/BFS-FRD-1002", headers=CUSTOMER_2).status_code == 200


def test_analyst_sees_any_case(client):
    assert client.get("/cases/BFS-FRD-1001", headers=ANALYST).status_code == 200
    assert client.get("/cases/BFS-FRD-1003", headers=ANALYST).status_code == 200
    assert client.get("/cases/BFS-FRD-9999", headers=ANALYST).status_code == 404


def test_created_case_scoped_to_token_identity(client):
    resp = client.post(
        "/cases",
        json={
            "transaction_id": "TXN-55002",
            "complaint_text": "charged twice again",
            "allegation_type": "duplicate",
            "customer_reported_location": "Pune",
        },
        headers=CUSTOMER_2,
    )
    assert resp.status_code == 201
    case = resp.json()
    assert case["customer_id"] == "CUST-2048"
    # The other customer cannot see it.
    assert client.get(f"/cases/{case['case_id']}", headers=CUSTOMER).status_code == 404
