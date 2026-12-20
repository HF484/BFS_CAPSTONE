"""Model factory driven entirely by environment variables.

GENAI_BACKEND must be set explicitly to "gemini" or "fake". If unset we
fail loudly -- we never silently substitute the fake model.
"""

import os

from app.genai.base import GenAIModel


class ModelConfigError(RuntimeError):
    """GenAI configuration is missing or invalid."""


def get_model() -> GenAIModel:
    backend = os.environ.get("GENAI_BACKEND", "").strip().lower()
    if not backend:
        raise ModelConfigError(
            "GENAI_BACKEND is not set; expected 'gemini' or 'fake'"
        )
    if backend == "fake":
        from app.genai.fake import FakeGenAIModel

        return FakeGenAIModel()
    if backend == "gemini":
        return _build_gemini()
    raise ModelConfigError(f"unknown GENAI_BACKEND {backend!r}")


def _build_gemini() -> GenAIModel:
    from app.genai.gemini import GeminiGenAIModel

    text_model = os.environ.get("GENAI_TEXT_MODEL", "").strip()
    embed_model = os.environ.get("GENAI_EMBED_MODEL", "").strip()
    if not text_model or not embed_model:
        raise ModelConfigError(
            "GENAI_TEXT_MODEL and GENAI_EMBED_MODEL must both be set"
        )
    timeout = float(os.environ.get("GENAI_TIMEOUT_SECONDS", "20"))
    retries = int(os.environ.get("GENAI_MAX_RETRIES", "2"))

    if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes"):
        project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "").strip()
        if not project or not location:
            raise ModelConfigError(
                "Vertex mode needs GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION"
            )
        return GeminiGenAIModel(
            text_model,
            embed_model,
            vertexai=True,
            project=project,
            location=location,
            timeout_seconds=timeout,
            max_retries=retries,
        )

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ModelConfigError(
            "No Gemini credentials: set GEMINI_API_KEY or configure Vertex "
            "(GOOGLE_GENAI_USE_VERTEXAI, GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION)"
        )
    return GeminiGenAIModel(
        text_model,
        embed_model,
        api_key=api_key,
        timeout_seconds=timeout,
        max_retries=retries,
    )
