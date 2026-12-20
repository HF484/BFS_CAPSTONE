"""Gemini implementation via the official google-genai SDK.

Supports API-key mode and Vertex AI (project + location); all names and
credentials come from the environment -- nothing model-specific is
hard-coded. Calls have a timeout and limited retries; failures return
UNAVAILABLE with a sanitized error (never raw messages that could leak
credentials).
"""

import time

from app.genai.base import EmbedResult, ModelResult, ModelStatus


# Structured gRPC/ErrorInfo reason codes meaning the backend service is
# switched off for the caller (org policy or API not enabled).
_DISABLED_SERVICE_REASONS = {
    "SERVICE_DISABLED",
    "SERVICE_DISABLED_INVALID",
    "RESOURCE_USAGE_RESTRICTION_VIOLATED",
    "CONSUMER_SUSPENDED",
}


def _error_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _error_reasons(exc: BaseException) -> set[str]:
    """Machine-readable ErrorInfo reason codes from structured details.
    These are fixed enum values, not free-text messages."""
    details = getattr(exc, "details", None)
    inner = details.get("error", details) if isinstance(details, dict) else {}
    reasons = set()
    if isinstance(inner, dict):
        for entry in inner.get("details") or []:
            if isinstance(entry, dict) and entry.get("reason"):
                reasons.add(str(entry["reason"]).upper())
    return reasons


def _error_category(code: int | None, status: str, reasons: set[str]) -> str:
    if reasons & _DISABLED_SERVICE_REASONS:
        return "disabled_service"
    if code == 403 or status == "PERMISSION_DENIED":
        return "permission"
    if code == 401 or status == "UNAUTHENTICATED":
        return "authentication"
    if code == 429 or status == "RESOURCE_EXHAUSTED":
        return "quota"
    if code == 404 or status == "NOT_FOUND":
        return "model_not_found"
    if code == 400 or status == "INVALID_ARGUMENT":
        return "invalid_request"
    return "provider_error"


def _safe_error(exc: BaseException) -> str:
    """Fixed message + HTTP code + safe category + exception type.
    Raw provider error text is never included -- it could leak
    credentials or internal detail."""
    code = _error_code(exc)
    status = str(getattr(exc, "status", "") or "").upper()
    category = _error_category(code, status, _error_reasons(exc))
    parts = ([f"http {code}"] if code is not None else [])
    parts += [category, type(exc).__name__]
    return "provider call failed (" + ", ".join(parts) + ")"


class GeminiGenAIModel:
    backend = "gemini"

    def __init__(
        self,
        text_model: str,
        embed_model: str,
        *,
        api_key: str | None = None,
        vertexai: bool = False,
        project: str | None = None,
        location: str | None = None,
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
    ) -> None:
        from google import genai
        from google.genai import types

        self._types = types
        http_options = types.HttpOptions(timeout=int(timeout_seconds * 1000))
        if vertexai:
            self._client = genai.Client(
                vertexai=True,
                project=project,
                location=location,
                http_options=http_options,
            )
        else:
            self._client = genai.Client(
                api_key=api_key, http_options=http_options
            )
        self.text_model = text_model
        self.embed_model = embed_model
        self._max_retries = max(1, max_retries)

    def generate(self, prompt: str, *, system: str | None = None) -> ModelResult:
        last: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                config = self._types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0,
                    response_mime_type="application/json",
                )
                resp = self._client.models.generate_content(
                    model=self.text_model, contents=prompt, config=config
                )
                return ModelResult(
                    ModelStatus.OK, resp.text, self.text_model, self.backend
                )
            except Exception as exc:  # provider errors -> retry, then UNAVAILABLE
                last = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
        return ModelResult(
            ModelStatus.UNAVAILABLE, None, self.text_model, self.backend,
            _safe_error(last) if last else "provider call failed",
        )

    def embed(self, texts: list[str]) -> EmbedResult:
        """Embed each text with its own request -- some embedding models
        accept only a single input per call."""
        vectors: list[list[float]] = []
        for text in texts:
            vec = self._embed_one(text)
            if vec is None:
                return EmbedResult(
                    ModelStatus.UNAVAILABLE, None, self.embed_model,
                    self.backend, self._last_error,
                )
            vectors.append(vec)
        return EmbedResult(
            ModelStatus.OK, vectors, self.embed_model, self.backend
        )

    def _embed_one(self, text: str) -> list[float] | None:
        last: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                resp = self._client.models.embed_content(
                    model=self.embed_model, contents=text
                )
                return list(resp.embeddings[0].values)
            except Exception as exc:
                last = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
        self._last_error = (
            _safe_error(last) if last else "provider call failed"
        )
        return None
