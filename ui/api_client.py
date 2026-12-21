"""HTTP client for the FinTrust API used by the Streamlit console.

Configuration comes from environment variables only:

    FINTRUST_UI_API_URL        base URL of the FastAPI service
    FINTRUST_UI_ANALYST_TOKEN  analyst bearer token

The token is sent only as an Authorization header -- it is never stored
in session state, never included in error messages, never rendered.

Every transport/HTTP failure is raised as ApiError with a `kind` the UI
maps to a friendly message; raw tracebacks never reach the screen.
"""

import os
from dataclasses import dataclass
from typing import Any

import httpx2

DEFAULT_API_URL = "http://127.0.0.1:8000"
LONG_TIMEOUT = 300.0  # investigations/comparisons call a real LLM


@dataclass
class ApiError(Exception):
    kind: str  # auth|forbidden|not_found|conflict|validation|server|unreachable
    message: str

    def __str__(self) -> str:  # noqa: D105 - never carries tokens/tracebacks
        return f"{self.kind}: {self.message}"


def _detail(resp: httpx2.Response) -> str:
    """Extract the API's error detail without assuming a shape."""
    try:
        body = resp.json()
    except Exception:
        return f"HTTP {resp.status_code}"
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):  # pydantic 422 shape
        return "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', []))}: {e.get('msg')}"
            for e in detail
        ) or "validation error"
    return str(detail) if detail else f"HTTP {resp.status_code}"


class ApiClient:
    """Thin wrapper over httpx2.Client. `transport` is injectable so
    tests can pass httpx2.MockTransport without any real socket."""

    def __init__(
        self,
        base_url: str,
        analyst_token: str,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        self._client = httpx2.Client(
            base_url=base_url.rstrip("/"),
            transport=transport,
            timeout=httpx2.Timeout(30.0),
        )
        self._headers = {"Authorization": f"Bearer {analyst_token}"}

    @classmethod
    def from_env(cls) -> "ApiClient":
        token = os.environ.get("FINTRUST_UI_ANALYST_TOKEN", "").strip()
        if not token:
            raise ApiError(
                "config",
                "FINTRUST_UI_ANALYST_TOKEN is not set; configure the "
                "demo analyst token in the environment or .env.",
            )
        return cls(
            base_url=os.environ.get("FINTRUST_UI_API_URL", DEFAULT_API_URL),
            analyst_token=token,
        )

    # -- plumbing ------------------------------------------------------

    def _call(
        self, method: str, path: str, *, long: bool = False, **kw
    ) -> Any:
        try:
            resp = self._client.request(
                method, path, headers=self._headers,
                timeout=LONG_TIMEOUT if long else 30.0, **kw,
            )
        except httpx2.TransportError:
            raise ApiError(
                "unreachable",
                "The FinTrust API is unreachable -- is the API server "
                "running? Start it with scripts/run_demo.sh.",
            )
        if resp.status_code < 400:
            return resp.json()
        detail = _detail(resp)
        code = resp.status_code
        if code == 401:
            raise ApiError("auth", "Not authenticated -- check the "
                                   "analyst token configuration.")
        if code == 403:
            raise ApiError("forbidden", "This action requires an analyst "
                                        "token.")
        if code == 404:
            raise ApiError("not_found", detail or "Not found.")
        if code == 409:
            raise ApiError("conflict", detail or "State conflict.")
        if code == 422:
            raise ApiError("validation", detail or "Validation error.")
        raise ApiError(
            "server", f"The API returned an error (HTTP {code}). "
                      "Check the API server logs.")

    # -- endpoints -----------------------------------------------------

    def list_cases(self) -> list[dict]:
        return self._call("GET", "/cases")

    def get_case(self, case_id: str) -> dict:
        return self._call("GET", f"/cases/{case_id}")

    def get_reconciliation(self, case_id: str) -> dict:
        return self._call("GET", f"/cases/{case_id}/reconciliation")

    def get_intake(self, case_id: str) -> dict:
        return self._call("GET", f"/cases/{case_id}/intake")

    def run_intake(self, case_id: str) -> dict:
        return self._call("POST", f"/cases/{case_id}/intake", long=True)

    def get_audit(self, case_id: str) -> list[dict]:
        return self._call("GET", f"/cases/{case_id}/audit")

    def start_investigation(self, case_id: str, runtime: str) -> dict:
        return self._call(
            "POST", f"/cases/{case_id}/investigations",
            json={"runtime": runtime}, long=True,
        )

    def get_investigation(self, run_id: str) -> dict:
        return self._call("GET", f"/investigations/{run_id}")

    def resume_investigation(self, run_id: str) -> dict:
        return self._call("POST", f"/investigations/{run_id}/resume",
                          long=True)

    def review(self, case_id: str, decision: str, rationale: str) -> dict:
        return self._call(
            "POST", f"/cases/{case_id}/review",
            json={"decision": decision, "rationale": rationale},
        )

    def compare(self, case_id: str) -> dict:
        return self._call("POST", f"/cases/{case_id}/compare", long=True)
