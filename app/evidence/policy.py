"""Banking policy evidence.

Keyword-based lookup behind the PolicyProvider interface so a RAG-backed
implementation can replace it later without touching callers. Only returns
chunks that exist in the policies table -- it never invents policy text.
"""

import sqlite3
from typing import Protocol

from app.evidence.base import EvidenceResult
from app.schemas import EvidenceStatus


class PolicyProvider(Protocol):
    """Interface for policy retrieval (keyword today, RAG later)."""

    def search(
        self, conn: sqlite3.Connection, query: str
    ) -> list[sqlite3.Row]:
        ...


class KeywordPolicyProvider:
    """Matches keywords stored per policy chunk against the query text."""

    def search(self, conn: sqlite3.Connection, query: str) -> list[sqlite3.Row]:
        query_terms = set(query.lower().replace(",", " ").split())
        rows = conn.execute(
            "SELECT chunk_id, doc_id, title, version, section, passage, keywords "
            "FROM policies"
        ).fetchall()
        scored = []
        for row in rows:
            keywords = {k.strip().lower() for k in row["keywords"].split(",") if k.strip()}
            hits = len(keywords & query_terms)
            if hits:
                scored.append((hits, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [row for _, row in scored]


class PolicyLookupTool:
    name = "policy"

    def __init__(self, provider: PolicyProvider | None = None) -> None:
        self.provider = provider or KeywordPolicyProvider()

    def fetch(self, conn: sqlite3.Connection, case: sqlite3.Row) -> EvidenceResult:
        # The lookup keys off the complaint text itself; the allegation enum
        # would always hit a keyword and could never return NOT_FOUND.
        query = case["complaint_text"]
        try:
            rows = self.provider.search(conn, query)
        except sqlite3.Error:
            return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)

        if not rows:
            return EvidenceResult(status=EvidenceStatus.NOT_FOUND)

        best = rows[0]
        return EvidenceResult(
            status=EvidenceStatus.FOUND,
            data={
                "doc_id": best["doc_id"],
                "title": best["title"],
                "version": best["version"],
                "section": best["section"],
                "chunk_id": best["chunk_id"],
                "passage": best["passage"],
            },
            source_ids=[best["chunk_id"]],
        )
