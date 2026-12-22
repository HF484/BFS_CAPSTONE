"""Banking policy evidence.

Two interchangeable PolicyProvider implementations behind the same
interface, selected at runtime by POLICY_SEARCH_METHOD ("rag" default,
"keyword" when explicitly configured). Both return scored hits and never
invent policy text -- chunks only come from the policies table.
"""

import json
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


# doc_id -> allegation category. POL-AUTH-004 governs the
# missing-authentication evidence at the heart of unauthorized claims;
# POL-HR-005 is generic routing context, never an allegation match.
_DOC_CATEGORY = {
    "POL-UNAUTH-001": "unauthorized",
    "POL-DUP-002": "duplicate",
    "POL-SUSP-003": "suspicious",
    "POL-AUTH-004": "unauthorized",
    "POL-HR-005": "review",
}

# Structured intake facts that carry retrieval semantics. Identifiers
# (amount, transaction_id, incident_time) and free text (summary) are
# deliberately excluded -- the query must stay bounded so injected
# complaint phrases cannot steer retrieval.
_FACT_QUERY_FIELDS = ("merchant", "location", "currency", "channel")

# Canonical policy-domain phrasing per allegation enum value. Derived
# only from the structured category -- never from complaint text -- so
# the query carries the vocabulary the policy corpus actually uses.
_CATEGORY_QUERY_TERMS = {
    "unauthorized": "unauthorized payment dispute card authentication",
    "duplicate": "duplicate payment charged twice identical",
    "suspicious": "suspicious transfer beneficiary unusual account",
}


def _latest_intake(conn: sqlite3.Connection, case_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT allegation_category, facts_json FROM intake_results "
        "WHERE case_id = ? ORDER BY version DESC LIMIT 1",
        (case_id,),
    ).fetchone()


def _policy_query(conn: sqlite3.Connection, case: sqlite3.Row) -> str:
    """Build the retrieval query from structured data only -- never the
    raw complaint text, so phrases like 'approve my refund' cannot steer
    which policy is retrieved.

    With an intake record: its allegation_category plus the bounded
    extracted facts. Without one (e.g. the reconciliation endpoint):
    the case's own allegation_type and reported location."""
    parts: list[str] = []
    intake = _latest_intake(conn, case["case_id"])
    if intake is not None:
        # Intake-derived signal only. When extraction found no category
        # the query stays thin and retrieval may legitimately abstain --
        # that is what keeps 'no matching policy' reachable.
        if intake["allegation_category"]:
            category = str(intake["allegation_category"])
            parts.append(category)
            terms = _CATEGORY_QUERY_TERMS.get(category)
            if terms:
                parts.append(terms)
        try:
            facts = json.loads(intake["facts_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            facts = {}
        for field in _FACT_QUERY_FIELDS:
            value = facts.get(field)
            if value:
                parts.append(str(value))
    else:
        # No intake yet (e.g. the reconciliation endpoint): fall back to
        # the case's own structured fields.
        allegation = str(case["allegation_type"])
        parts.append(allegation)
        terms = _CATEGORY_QUERY_TERMS.get(allegation)
        if terms:
            parts.append(terms)
    parts.append(str(case["customer_reported_location"]))
    return " ".join(p for p in parts if p)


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
        # Structured query only -- the raw complaint text is never sent
        # to the retriever, so injected phrases cannot steer retrieval.
        query = _policy_query(conn, case)
        try:
            hits = self.provider.search(conn, query)
        except Exception:
            return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)

        method = getattr(self.provider, "method", "keyword")
        allegation = str(case["allegation_type"])
        top_score = getattr(self.provider, "top_score", None)
        if not hits:
            return EvidenceResult(
                status=EvidenceStatus.NOT_FOUND,
                data={
                    "retrieval_method": method,
                    "allegation_category": allegation,
                    "top_score": top_score,
                },
            )

        # Prefer a policy whose category matches the case allegation;
        # when only other categories score, the best hit is still
        # returned but flagged so the analyst sees the mismatch.
        matching = [
            h for h in hits
            if _DOC_CATEGORY.get(h.chunk["doc_id"]) == allegation
        ]
        best_hit = matching[0] if matching else hits[0]
        best = best_hit.chunk
        policy_category = _DOC_CATEGORY.get(best["doc_id"])
        return EvidenceResult(
            status=EvidenceStatus.FOUND,
            data={
                "doc_id": best["doc_id"],
                "title": best["title"],
                "version": best["version"],
                "section": best["section"],
                "chunk_id": best["chunk_id"],
                "passage": best["passage"],
                "allegation_category": allegation,
                "policy_category": policy_category,
                "category_match": policy_category == allegation,
                "retrieval_method": best_hit.method,
                "retrieval_query": query,
                "score": best_hit.score,
                "top_score": top_score,
            },
            source_ids=[best["chunk_id"]],
        )
