"""One small interface for text generation and embeddings.

Implementations never raise provider exceptions to callers: on failure
they return status=UNAVAILABLE so callers can abstain cleanly.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class ModelStatus(StrEnum):
    OK = "OK"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class ModelResult:
    status: ModelStatus
    text: str | None
    model: str
    backend: str  # "gemini" | "fake"
    error: str | None = None


@dataclass
class EmbedResult:
    status: ModelStatus
    vectors: list[list[float]] | None
    model: str
    backend: str
    error: str | None = None


class GenAIModel(Protocol):
    backend: str

    def generate(self, prompt: str, *, system: str | None = None) -> ModelResult:
        ...

    def embed(self, texts: list[str]) -> EmbedResult:
        ...
