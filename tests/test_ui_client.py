"""Tests for the Streamlit console's API client.

Uses httpx2.MockTransport fakes -- no real socket, no FastAPI server,
no Streamlit runtime. Asserts request shapes (method, path, headers,
body) and that every failure maps to a friendly ApiError kind whose
message never contains the token or a traceback.
"""

import json

import httpx2
import pytest

from ui.api_client import ApiClient, ApiError

TOKEN = "secret-analyst-token-xyz"


def _client(handler) -> tuple[ApiClient, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    def spy(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return handler(request)

    return ApiClient("http://api.test", TOKEN,
                     transport=httpx2.MockTransport(spy)), seen


def _ok(payload):
    def handler(request):
        return httpx2.Response(200, json=payload)
    return handler


def test_analyst_token_sent_as_header_only():
    client, seen = _client(_ok([]))
    client.list_cases()
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"
    # and never appears in the URL
    assert TOKEN not in str(seen[0].url)


def test_list_cases_get():
    client, seen = _client(_ok([{"case_id": "BFS-FRD-1001"}]))
    out = client.list_cases()
    assert out == [{"case_id": "BFS-FRD-1001"}]
    assert seen[0].method == "GET" and seen[0].url.path == "/cases"


def test_start_investigation_posts_runtime():
    client, seen = _client(_ok({"run_id": "INV-1"}))
    client.start_investigation("BFS-FRD-1001", "adk")
    req = seen[0]
    assert req.method == "POST"
    assert req.url.path == "/cases/BFS-FRD-1001/investigations"
    assert json.loads(req.content) == {"runtime": "adk"}


def test_review_posts_decision_and_rationale():
    client, seen = _client(_ok({"decision": "approve"}))
    client.review("BFS-FRD-1001", "approve", "solid rationale")
    assert json.loads(seen[0].content) == {
        "decision": "approve", "rationale": "solid rationale"}


def test_compare_posts_to_compare_endpoint():
    client, seen = _client(_ok({"comparison_id": "CMP-1"}))
    client.compare("BFS-FRD-1001")
    assert seen[0].method == "POST"
    assert seen[0].url.path == "/cases/BFS-FRD-1001/compare"


@pytest.mark.parametrize(
    "code,kind",
    [(401, "auth"), (403, "forbidden"), (404, "not_found"),
     (409, "conflict"), (422, "validation"), (500, "server"),
     (503, "server")],
)
def test_error_mapping(code, kind):
    client, _ = _client(lambda r: httpx2.Response(
        code, json={"detail": "nope"}))
    with pytest.raises(ApiError) as err:
        client.get_case("BFS-FRD-1001")
    assert err.value.kind == kind


def test_validation_error_extracts_pydantic_detail():
    detail = [{"loc": ["body", "rationale"], "msg": "field required"}]
    client, _ = _client(lambda r: httpx2.Response(422, json={"detail": detail}))
    with pytest.raises(ApiError) as err:
        client.review("X", "approve", "")
    assert err.value.kind == "validation"
    assert "rationale" in err.value.message


def test_unreachable_maps_transport_error():
    def boom(request):
        raise httpx2.ConnectError("refused")
    client, _ = _client(boom)
    with pytest.raises(ApiError) as err:
        client.list_cases()
    assert err.value.kind == "unreachable"


def test_error_messages_never_contain_token_or_traceback():
    for code in (401, 403, 404, 409, 422, 500):
        client, _ = _client(lambda r: httpx2.Response(
            code, json={"detail": "server said no"}))
        try:
            client.get_case("X")
        except ApiError as exc:
            assert TOKEN not in str(exc)
            assert "Traceback" not in str(exc)
        else:  # pragma: no cover
            raise AssertionError("expected ApiError")


def test_from_env_requires_token(monkeypatch):
    monkeypatch.delenv("FINTRUST_UI_ANALYST_TOKEN", raising=False)
    with pytest.raises(ApiError) as err:
        ApiClient.from_env()
    assert err.value.kind == "config"


def test_from_env_uses_env_vars(monkeypatch):
    monkeypatch.setenv("FINTRUST_UI_API_URL", "http://x:1/")
    monkeypatch.setenv("FINTRUST_UI_ANALYST_TOKEN", TOKEN)
    client = ApiClient.from_env()
    assert client._client.base_url == "http://x:1"
    assert client._analyst_headers["Authorization"] == f"Bearer {TOKEN}"


# ------------------------------------------------------------ customer

CUST_TOKEN = "secret-customer-token-abc"


def _cust_client(handler) -> tuple[ApiClient, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    def spy(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return handler(request)

    return ApiClient("http://api.test", TOKEN, customer_token=CUST_TOKEN,
                     transport=httpx2.MockTransport(spy)), seen


def test_create_case_uses_customer_token():
    client, seen = _cust_client(_ok({"case_id": "BFS-FRD-2001"}))
    payload = {
        "transaction_id": "TXN-1", "complaint_text": "hello",
        "allegation_type": "unauthorized",
        "customer_reported_location": "Pune",
    }
    out = client.create_case(payload)
    assert out["case_id"] == "BFS-FRD-2001"
    req = seen[0]
    assert req.method == "POST" and req.url.path == "/cases"
    assert req.headers["authorization"] == f"Bearer {CUST_TOKEN}"
    assert json.loads(req.content) == payload


def test_list_my_cases_uses_customer_token_and_mine_path():
    client, seen = _cust_client(_ok([]))
    client.list_my_cases()
    req = seen[0]
    assert req.method == "GET" and req.url.path == "/cases/mine"
    assert req.headers["authorization"] == f"Bearer {CUST_TOKEN}"


def test_get_my_case_uses_customer_token():
    client, seen = _cust_client(_ok({"case_id": "BFS-FRD-2001"}))
    client.get_my_case("BFS-FRD-2001")
    req = seen[0]
    assert req.url.path == "/cases/BFS-FRD-2001"
    assert req.headers["authorization"] == f"Bearer {CUST_TOKEN}"


def test_analyst_calls_still_use_analyst_token():
    client, seen = _cust_client(_ok([]))
    client.list_cases()
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"


def test_customer_call_without_token_is_friendly_config_error():
    client, _ = _client(_ok([]))  # no customer token configured
    with pytest.raises(ApiError) as err:
        client.list_my_cases()
    assert err.value.kind == "config"
    assert CUST_TOKEN not in str(err.value)
    assert TOKEN not in str(err.value)


def test_from_env_reads_customer_token(monkeypatch):
    monkeypatch.setenv("FINTRUST_UI_ANALYST_TOKEN", TOKEN)
    monkeypatch.setenv("FINTRUST_UI_CUSTOMER_TOKEN", CUST_TOKEN)
    client = ApiClient.from_env()
    assert client._customer_headers["Authorization"] == f"Bearer {CUST_TOKEN}"
