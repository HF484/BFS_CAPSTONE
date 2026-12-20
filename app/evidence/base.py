"""Shared evidence-tool protocol and result type."""

import sqlite3
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.schemas import EvidenceStatus


@dataclass
class EvidenceResult:
    status: EvidenceStatus
    data: dict[str, Any] | None = None
    source_ids: list[str] = field(default_factory=list)


class EvidenceTool(Protocol):
    """Read-only lookup against one evidence source.

    Implementations must return EvidenceResult(status=UNAVAILABLE) when the
    backing source cannot be reached -- they must not fabricate data.
    """

    name: str

    def fetch(self, conn: sqlite3.Connection, case: sqlite3.Row) -> EvidenceResult:
        ...
