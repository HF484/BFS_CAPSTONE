"""GET /cases and POST /cases/{id}/compare tests.

Compare runs both runtimes in comparison mode: identical business
results, but no case status change, no human-review gate, no review
record and no investigations row -- the official flow is untouched.
"""

import pytest

from app.genai.fake import FakeGenAIModel
from app.investigation import service as inv_service
from app.auth import Actor

from tests.conftest import ANALYST, CUSTOMER

ANALYST_ACTOR = Actor(role="analyst", subject_id="ANALYST-001")


# ---------------------------------------------------------------- GET /cases

def test_list_cases_returns_index(client):
    resp = client.get("/cases", headers=ANALYST)
    assert resp.status_code == 200, resp.text
    cases = resp.json()
    ids = [c["case_id"] for c in cases]
    assert ids == ["BFS-FRD-1001", "BFS-FRD-1002", "BFS-FRD-1003"]
    for c in cases:
        assert set(c) == {"case_id", "allegation_type", "status",
                          "created_at"}
        assert "complaint_text" not in c


def test_list_cases_is_audited(client, db_conn):
    assert client.get("/cases", headers=ANALYST).status_code == 200
    row = db_conn.execute(
        "SELECT action, detail FROM audit_events WHERE action='cases_listed'"
    ).fetchone()
    assert row is not None
    assert '"count": 3' in row["detail"]


def test_list_cases_access_control(client):
    assert client.get("/cases", headers=CUSTOMER).status_code == 403
    assert client.get("/cases").status_code == 401


# ------------------------------------------------------------ GET /cases/mine

def test_list_my_cases_returns_only_own(client):
    """Each seed case belongs to a different customer: CUST-1024 owns
    only BFS-FRD-1001."""
    resp = client.get("/cases/mine", headers=CUSTOMER)
    assert resp.status_code == 200, resp.text
    ids = [c["case_id"] for c in resp.json()]
    assert ids == ["BFS-FRD-1001"]


def test_list_my_cases_other_customer(client):
    from tests.conftest import CUSTOMER_2, CUSTOMER_3
    resp = client.get("/cases/mine", headers=CUSTOMER_2)
    assert resp.status_code == 200
    assert [c["case_id"] for c in resp.json()] == ["BFS-FRD-1002"]
    resp = client.get("/cases/mine", headers=CUSTOMER_3)
    assert [c["case_id"] for c in resp.json()] == ["BFS-FRD-1003"]


def test_list_my_cases_is_audited(client, db_conn):
    client.get("/cases/mine", headers=CUSTOMER)
    row = db_conn.execute(
        "SELECT actor_id, detail FROM audit_events "
        "WHERE action='cases_listed' AND actor_id='CUST-1024'"
    ).fetchone()
    assert row is not None
    assert '"scope": "own"' in row["detail"]


def test_list_my_cases_access_control(client):
    assert client.get("/cases/mine", headers=ANALYST).status_code == 403
    assert client.get("/cases/mine").status_code == 401


# ------------------------------------------------------------- POST /compare

def test_compare_returns_both_runtimes_and_metrics(client):
    resp = client.post("/cases/BFS-FRD-1001/compare", headers=ANALYST)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["case_id"] == "BFS-FRD-1001"
    for name in ("langgraph", "adk"):
        half = body[name]
        assert half["runtime"] == name
        assert half["result"]["status"] == "COMPARISON"
        assert half["result"]["review_priority"] == "HIGH"
        assert half["result"]["recommended_route"] == "EXPEDITED_HUMAN_REVIEW"
        # ADK adds two read-only helper tool calls (intake record +
        # evidence summary) on top of the four evidence fetches.
        expected_tools = 4 if name == "langgraph" else 6
        assert half["steps"] >= 1 and half["tool_calls"] == expected_tools
        assert half["model_calls"] >= 1
        assert half["total_latency_ms"] >= 0
        assert half["trace"]
    # identical business results across runtimes
    lg, adk = body["langgraph"]["result"], body["adk"]["result"]
    assert lg["priority_reasons"] == adk["priority_reasons"]
    assert lg["indicators"] == adk["indicators"]
    lg_verdicts = {c["claim_checked"]: c["verdict"] for c in lg["checks"]}
    adk_verdicts = {c["claim_checked"]: c["verdict"] for c in adk["checks"]}
    assert lg_verdicts == adk_verdicts


def test_compare_leaves_case_and_review_state_untouched(client, db_conn):
    resp = client.post("/cases/BFS-FRD-1001/compare", headers=ANALYST)
    assert resp.status_code == 200
    # case status untouched: OPEN stays OPEN (no auto-submit)
    case = client.get("/cases/BFS-FRD-1001", headers=ANALYST).json()
    assert case["status"] == "OPEN"
    # no review record, no investigations row
    assert db_conn.execute(
        "SELECT COUNT(*) c FROM reviews").fetchone()["c"] == 0
    assert db_conn.execute(
        "SELECT COUNT(*) c FROM investigations").fetchone()["c"] == 0
    # the comparison itself is stored and audited once
    assert db_conn.execute(
        "SELECT COUNT(*) c FROM comparisons").fetchone()["c"] == 1
    actions = [r["action"] for r in db_conn.execute(
        "SELECT action FROM audit_events")]
    assert actions.count("comparison_run") == 1
    assert "investigation_started" not in actions
    assert "submitted_for_review" not in actions
    # evidence access is still audited -- per source, per runtime
    assert actions.count("evidence_accessed") == 8


def test_compare_does_not_block_or_consume_the_real_flow(client):
    """After a comparison, the case can still be investigated for real
    and reviewed through the normal gate."""
    assert client.post(
        "/cases/BFS-FRD-1001/compare", headers=ANALYST).status_code == 200
    resp = client.post(
        "/cases/BFS-FRD-1001/investigations",
        json={"runtime": "langgraph"}, headers=ANALYST)
    assert resp.status_code == 201, resp.text
    assert resp.json()["status"] == "AWAITING_HUMAN_REVIEW"
    review = client.post(
        "/cases/BFS-FRD-1001/review",
        json={"decision": "approve", "rationale": "post-compare review"},
        headers=ANALYST)
    assert review.status_code == 200


def test_compare_on_pending_case_leaves_status(client, db_conn):
    db_conn.execute(
        "UPDATE cases SET status='PENDING_HUMAN_REVIEW' "
        "WHERE case_id='BFS-FRD-1001'")
    db_conn.commit()
    resp = client.post("/cases/BFS-FRD-1001/compare", headers=ANALYST)
    assert resp.status_code == 200
    assert db_conn.execute(
        "SELECT status FROM cases WHERE case_id='BFS-FRD-1001'"
    ).fetchone()["status"] == "PENDING_HUMAN_REVIEW"


def test_compare_access_control(client):
    assert client.post(
        "/cases/BFS-FRD-1001/compare", headers=CUSTOMER).status_code == 403
    assert client.post("/cases/BFS-FRD-1001/compare").status_code == 401
    assert client.post(
        "/cases/NOPE-1/compare", headers=ANALYST).status_code == 404


def test_compare_service_level_outage_still_completes(db_conn):
    """A broken evidence tool degrades the comparison to UNAVAILABLE but
    both halves still produce a report."""
    from tests.test_investigation_adk import _registry_with
    case = db_conn.execute(
        "SELECT * FROM cases WHERE case_id = 'BFS-FRD-1001'"
    ).fetchone()
    out = inv_service.compare_investigations(
        db_conn, ANALYST_ACTOR, case,
        model=FakeGenAIModel(), registry=_registry_with("device"),
        model_injected=True,
    )
    for half in (out.langgraph, out.adk):
        assert half.result.status == "COMPARISON"
        assert half.result.unavailable_evidence
        assert half.result.review_priority == "HIGH"
