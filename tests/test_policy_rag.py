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


def test_policy_embeddings_cached_for_app_lifetime(db_conn):
    """A fresh provider instance reuses cached chunk vectors: only the
    query is embedded on subsequent reconciliations."""
    from app.evidence.policy import _EMBED_CACHE, RAGPolicyProvider
    from app.genai import FakeGenAIModel

    _EMBED_CACHE.clear()

    class CountingFake(FakeGenAIModel):
        def __init__(self):
            super().__init__()
            self.embed_calls = []

        def embed(self, texts):
            self.embed_calls.append(list(texts))
            return super().embed(texts)

    model = CountingFake()
    registry1, _ = _rag_registry(model)
    _reconcile(db_conn, registry1)
    assert [len(c) for c in model.embed_calls] == [1, 5]  # query + chunks

    # New provider instance -- same module-level cache.
    registry2, _ = _rag_registry(model)
    _reconcile(db_conn, registry2)
    assert [len(c) for c in model.embed_calls] == [1, 5, 1]

    _EMBED_CACHE.clear()


def test_gemini_embed_sends_one_text_per_request():
    """gemini-embedding-001 accepts a single input per call -- the client
    must fan texts out to individual requests."""
    from app.genai.base import ModelStatus
    from app.genai.gemini import GeminiGenAIModel

    calls = []

    class _Models:
        def embed_content(self, model, contents):
            calls.append(contents)
            class _E:
                values = [0.1, 0.2]
            class _R:
                embeddings = [_E()]
            return _R()

    class _Client:
        models = _Models()

    model = GeminiGenAIModel.__new__(GeminiGenAIModel)
    model._client = _Client()
    model.embed_model = "embed-x"
    model._max_retries = 1

    result = model.embed(["alpha", "beta", "gamma"])
    assert calls == ["alpha", "beta", "gamma"]  # three separate requests
    assert result.status == ModelStatus.OK
    assert len(result.vectors) == 3


def test_factory_fails_clearly_without_backend(monkeypatch):
    monkeypatch.delenv("GENAI_BACKEND", raising=False)
    from app.genai.factory import ModelConfigError, get_model

    try:
        get_model()
    except ModelConfigError as exc:
        assert "GENAI_BACKEND" in str(exc)
    else:
        raise AssertionError("expected ModelConfigError")


def test_pytest_never_uses_real_gemini_settings(env):
    """Hard guarantee: the test session cannot reach real Gemini even if
    a developer's .env holds live credentials."""
    import os

    assert os.environ["GENAI_BACKEND"] == "fake"
    for var in (
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GENAI_TEXT_MODEL",
        "GENAI_EMBED_MODEL", "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION",
    ):
        assert var not in os.environ


def test_check_model_loads_dotenv(tmp_path, monkeypatch):
    """The script loads .env like the app does -- GENAI_BACKEND read
    from a local .env file, not just the process environment."""
    (tmp_path / ".env").write_text("GENAI_BACKEND=fake\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GENAI_BACKEND", raising=False)

    import scripts.check_model as check_model

    assert check_model.main() == 0


def test_intake_audit_has_no_secret_material(client):
    client.post("/cases/BFS-FRD-1001/intake", headers=ANALYST)
    events = client.get("/cases/BFS-FRD-1001/audit", headers=ANALYST).json()
    for e in events:
        assert "api_key" not in json.dumps(e["detail"]).lower()
