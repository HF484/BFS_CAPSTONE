"""Policy RAG: embedding retrieval behind the PolicyProvider interface,
citation + score, abstention below threshold, outage handling. Fake model
only -- no network."""

import json

from tests.conftest import ANALYST


def _rag_registry(model, threshold=0.05):
    from app.evidence import (
        CustomerHistoryTool,
        DeviceEvidenceTool,
        PolicyLookupTool,
        TransactionEvidenceTool,
    )
    from app.evidence.policy import RAGPolicyProvider
    from app.services.reconciliation import EvidenceRegistry

    provider = RAGPolicyProvider(model_factory=lambda: model, threshold=threshold)
    return EvidenceRegistry(
        tools=(
            TransactionEvidenceTool(),
            DeviceEvidenceTool(),
            CustomerHistoryTool(),
            PolicyLookupTool(provider=provider),
        )
    ), provider


def _reconcile(db_conn, registry, case_id="BFS-FRD-1001"):
    from app.auth import Actor
    from app.services.reconciliation import reconcile

    case = db_conn.execute(
        "SELECT * FROM cases WHERE case_id = ?", (case_id,)
    ).fetchone()
    return reconcile(
        db_conn, Actor(role="analyst", subject_id="ANALYST-001"), case,
        registry=registry,
    ).model_dump()


def _policy_check(report):
    return next(
        c for c in report["checks"]
        if c["claim_checked"].endswith(": governing banking policy")
    )


def test_rag_returns_citation_and_score(db_conn):
    from app.genai import FakeGenAIModel

    registry, provider = _rag_registry(FakeGenAIModel())
    report = _reconcile(db_conn, registry)
    check = _policy_check(report)
    assert check["verdict"] == "INFORMATIONAL"
    assert check["policy"]["doc_id"] == "POL-UNAUTH-001"
    assert check["policy"]["chunk_id"] == "POL-UNAUTH-001-C1"
    assert check["evidence"]["retrieval_method"] == "rag"
    assert check["evidence"]["score"] is not None
    assert provider.top_score is not None


def test_rag_abstains_below_threshold_with_top_score(db_conn):
    from app.genai import FakeGenAIModel

    registry, provider = _rag_registry(FakeGenAIModel(), threshold=0.99)
    report = _reconcile(db_conn, registry)
    check = _policy_check(report)
    assert check["verdict"] == "MISSING"
    assert check["policy"] is None
    # The top similarity score is still reported even when abstaining.
    assert check["evidence"]["top_score"] is not None
    assert check["evidence"]["top_score"] < 0.99


def test_rag_gibberish_query_abstains(db_conn):
    from app.genai import FakeGenAIModel

    registry, _ = _rag_registry(FakeGenAIModel(), threshold=0.5)
    db_conn.execute(
        "INSERT INTO transactions VALUES ('TXN-90001', 'CUST-1024', 100, "
        "'INR', 'upi', 'Shop', '2026-12-18T10:00:00+05:30', 'settled', 'Pune')"
    )
    db_conn.execute(
        "INSERT INTO cases VALUES ('BFS-FRD-9100', 'CUST-1024', 'TXN-90001', "
        "'zzz qqq jjj kkk', 'unauthorized', 'Pune', 'OPEN', "
        "'2026-12-18T10:05:00+00:00')"
    )
    db_conn.commit()
    report = _reconcile(db_conn, registry, case_id="BFS-FRD-9100")
    check = _policy_check(report)
    assert check["verdict"] == "MISSING"
    assert check["evidence"]["retrieval_method"] == "rag"


def test_rag_model_outage_is_unavailable(db_conn):
    from app.genai import FakeGenAIModel

    registry, _ = _rag_registry(FakeGenAIModel(available=False))
    report = _reconcile(db_conn, registry)
    check = _policy_check(report)
    assert check["verdict"] == "UNAVAILABLE"


def test_rag_via_api_when_method_configured(client, monkeypatch):
    monkeypatch.setenv("POLICY_SEARCH_METHOD", "rag")
    monkeypatch.setenv("POLICY_RAG_THRESHOLD", "0.05")
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    check = _policy_check(report)
    assert check["evidence"]["retrieval_method"] == "rag"
    assert check["verdict"] in ("INFORMATIONAL", "MISSING")

    events = client.get("/cases/BFS-FRD-1001/audit", headers=ANALYST).json()
    policy_events = [
        e for e in events
        if e["action"] == "evidence_accessed" and e["detail"]["tool"] == "policy"
    ]
    assert policy_events[-1]["detail"]["retrieval_method"] == "rag"


def test_keyword_method_reported(client, monkeypatch):
    monkeypatch.setenv("POLICY_SEARCH_METHOD", "keyword")
    report = client.get(
        "/cases/BFS-FRD-1001/reconciliation", headers=ANALYST
    ).json()
    check = _policy_check(report)
    assert check["evidence"]["retrieval_method"] == "keyword"
    assert check["policy"]["doc_id"] == "POL-UNAUTH-001"


def test_factory_fails_clearly_without_backend(monkeypatch):
    monkeypatch.delenv("GENAI_BACKEND", raising=False)
    from app.genai.factory import ModelConfigError, get_model

    try:
        get_model()
    except ModelConfigError as exc:
        assert "GENAI_BACKEND" in str(exc)
    else:
        raise AssertionError("expected ModelConfigError")


def test_intake_audit_has_no_secret_material(client):
    client.post("/cases/BFS-FRD-1001/intake", headers=ANALYST)
    events = client.get("/cases/BFS-FRD-1001/audit", headers=ANALYST).json()
    for e in events:
        assert "api_key" not in json.dumps(e["detail"]).lower()
