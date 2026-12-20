"""Banking policy evidence.

Two interchangeable PolicyProvider implementations behind the same
interface, selected at runtime by POLICY_SEARCH_METHOD ("rag" default,
"keyword" when explicitly configured). Both return scored hits and never
invent policy text -- chunks only come from the policies table.
"""

import math
import sqlite3
from dataclasses import dataclass
from typing import Protocol

from app.config import get_policy_search_method, get_rag_threshold
from app.evidence.base import EvidenceResult
from app.schemas import EvidenceStatus


@dataclass
class PolicyHit:
    chunk: sqlite3.Row
    score: float | None
    method: str  # "keyword" | "rag"


class PolicyProvider(Protocol):
    """Interface for policy retrieval (keyword today, RAG-ready)."""

    method: str

    def search(self, conn: sqlite3.Connection, query: str) -> list[PolicyHit]:
        ...


class KeywordPolicyProvider:
    """Matches keywords stored per policy chunk against the query text."""

    method = "keyword"

    def search(self, conn: sqlite3.Connection, query: str) -> list[PolicyHit]:
        query_terms = set(query.lower().replace(",", " ").split())
        rows = conn.execute(
            "SELECT chunk_id, doc_id, title, version, section, passage, keywords "
            "FROM policies"
        ).fetchall()
        hits = []
        for row in rows:
            keywords = {k.strip().lower() for k in row["keywords"].split(",") if k.strip()}
            found = len(keywords & query_terms)
            if found:
                hits.append(PolicyHit(chunk=row, score=float(found), method=self.method))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits


class PolicyRetrievalError(RuntimeError):
    """The embedding model could not be reached for RAG retrieval."""


# App-lifetime cache of policy chunk embeddings, keyed by
# (embed model name, chunk id, policy version) so vectors are computed
# once per (model, version) rather than once per case.
_EMBED_CACHE: dict[tuple[str, str, str], list[float]] = {}


class RAGPolicyProvider:
    """Embedding + cosine-similarity retrieval over the policy chunks.

    Abstains (returns no hits) when the top score is below the configured
    threshold; the top score is always exposed for reporting.
    """

    method = "rag"

    def __init__(self, model_factory=None, threshold: float | None = None) -> None:
        from app.genai.factory import get_model

        self._factory = model_factory or get_model
        self.threshold = get_rag_threshold() if threshold is None else threshold
        self.top_score: float | None = None

    def search(self, conn: sqlite3.Connection, query: str) -> list[PolicyHit]:
        rows = conn.execute(
            "SELECT chunk_id, doc_id, title, version, section, passage, keywords "
            "FROM policies"
        ).fetchall()
        self.top_score = None
        if not rows:
            return []

        model = self._factory()  # raises ModelConfigError when misconfigured
        model_name = getattr(model, "embed_model", "unknown")
        query_vec = self._embed(model, [query], "query")[0]

        missing = [
            r for r in rows
            if (model_name, r["chunk_id"], r["version"]) not in _EMBED_CACHE
        ]
        if missing:
            texts = [f"{r['title']} {r['passage']}" for r in missing]
            vectors = self._embed(model, texts, "policy chunks")
            for r, v in zip(missing, vectors):
                _EMBED_CACHE[(model_name, r["chunk_id"], r["version"])] = v

        scored = sorted(
            (
                (
                    _cosine(
                        query_vec,
                        _EMBED_CACHE[(model_name, r["chunk_id"], r["version"])],
                    ),
                    r,
                )
                for r in rows
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        self.top_score = scored[0][0]
        return [
            PolicyHit(chunk=r, score=s, method=self.method)
            for s, r in scored
            if s >= self.threshold
        ]

    @staticmethod
    def _embed(model, texts: list[str], what: str) -> list[list[float]]:
        from app.genai.base import ModelStatus

        result = model.embed(texts)
        if result.status != ModelStatus.OK or result.vectors is None:
            raise PolicyRetrievalError(f"could not embed {what}")
        return result.vectors


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def build_policy_provider() -> PolicyProvider:
    """Runtime selection: RAG is the default; keyword only when
    POLICY_SEARCH_METHOD=keyword is explicitly set."""
    if get_policy_search_method() == "keyword":
        return KeywordPolicyProvider()
    return RAGPolicyProvider()


class PolicyLookupTool:
    name = "policy"

    def __init__(self, provider: PolicyProvider | None = None) -> None:
        self.provider = provider or build_policy_provider()

    def fetch(self, conn: sqlite3.Connection, case: sqlite3.Row) -> EvidenceResult:
        # The lookup keys off the complaint text itself; the allegation enum
        # would always hit a keyword and could never return NOT_FOUND.
        query = case["complaint_text"]
        try:
            hits = self.provider.search(conn, query)
        except Exception:
            return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)

        method = getattr(self.provider, "method", "keyword")
        if not hits:
            return EvidenceResult(
                status=EvidenceStatus.NOT_FOUND,
                data={
                    "retrieval_method": method,
                    "top_score": getattr(self.provider, "top_score", None),
                },
            )

        best = hits[0].chunk
        return EvidenceResult(
            status=EvidenceStatus.FOUND,
            data={
                "doc_id": best["doc_id"],
                "title": best["title"],
                "version": best["version"],
                "section": best["section"],
                "chunk_id": best["chunk_id"],
                "passage": best["passage"],
                "retrieval_method": hits[0].method,
                "score": hits[0].score,
            },
            source_ids=[best["chunk_id"]],
        )
