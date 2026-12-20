"""GenAI model layer: one small interface for text generation and
embeddings, with a Gemini implementation (google-genai SDK) and a
deterministic fake for tests and offline use."""

from app.genai.base import EmbedResult, GenAIModel, ModelResult, ModelStatus
from app.genai.factory import ModelConfigError, get_model
from app.genai.fake import FakeGenAIModel

__all__ = [
    "EmbedResult",
    "GenAIModel",
    "ModelResult",
    "ModelStatus",
    "ModelConfigError",
    "get_model",
    "FakeGenAIModel",
]
