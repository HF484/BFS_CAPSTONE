"""Gemini implementation via the official google-genai SDK.

Supports API-key mode and Vertex AI (project + location); all names and
credentials come from the environment -- nothing model-specific is
hard-coded. Calls have a timeout and limited retries; failures return
UNAVAILABLE with a sanitized error (never raw messages that could leak
credentials).
"""

import re
import time

from app.genai.base import EmbedResult, ModelResult, ModelStatus

_SECRET_RE = re.compile(
    r"(key|api_key|apikey|token|access_token|secret)=\S+", re.I
)


def _sanitize(exc: BaseException) -> str:
    """Error text safe to log/store: class name + message with secrets
    and query strings stripped."""
    msg = _SECRET_RE.sub(r"\1=<redacted>", str(exc))
    msg = re.sub(r"\?.*", "", msg)  # strip URL query strings
    return f"{type(exc).__name__}: {msg[:200]}"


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
        self._text_model = text_model
        self._embed_model = embed_model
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
                    model=self._text_model, contents=prompt, config=config
                )
                return ModelResult(
                    ModelStatus.OK, resp.text, self._text_model, self.backend
                )
            except Exception as exc:  # provider errors -> retry, then UNAVAILABLE
                last = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
        return ModelResult(
            ModelStatus.UNAVAILABLE, None, self._text_model, self.backend,
            _sanitize(last) if last else "unknown error",
        )

    def embed(self, texts: list[str]) -> EmbedResult:
        last: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                resp = self._client.models.embed_content(
                    model=self._embed_model, contents=texts
                )
                vectors = [list(e.values) for e in resp.embeddings]
                return EmbedResult(
                    ModelStatus.OK, vectors, self._embed_model, self.backend
                )
            except Exception as exc:
                last = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
        return EmbedResult(
            ModelStatus.UNAVAILABLE, None, self._embed_model, self.backend,
            _sanitize(last) if last else "unknown error",
        )
