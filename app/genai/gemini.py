"""Gemini implementation via the official google-genai SDK.

Supports API-key mode and Vertex AI (project + location); all names and
credentials come from the environment -- nothing model-specific is
hard-coded. Calls have a timeout and limited retries; failures return
UNAVAILABLE with a sanitized error (never raw messages that could leak
credentials).
"""

import time

from app.genai.base import EmbedResult, ModelResult, ModelStatus


def _safe_error(exc: BaseException) -> str:
    """Fixed safe message + exception type only -- raw provider error
    text is never returned or logged (it could contain credentials)."""
    return f"provider call failed ({type(exc).__name__})"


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
