"""Deterministic fake model for tests and offline use.

Extraction is heuristic but honest: it only reports values it can find in
the complaint text, and leaves everything else null. Embeddings are
normalized hash-bucket token counts, so cosine similarity is meaningful
(identical text -> 1.0, shared tokens -> proportional overlap) but not
semantic.
"""

import hashlib
import json
import math
import re

from app.genai.base import EmbedResult, ModelResult, ModelStatus

BEGIN_MARKER = "<<<BEGIN_COMPLAINT>>>"
END_MARKER = "<<<END_COMPLAINT>>>"

_ALLEGATION_RULES = [
    ("duplicate", re.compile(r"\b(twice|duplicate|charged twice|double.?charged)\b", re.I)),
    ("unauthorized", re.compile(r"\b(did not|didn'?t|never|not\s+authori[sz]ed?)\b.{0,40}\b(make|authori[sz]e|send|initiate)\w*\b|\bunauthori[sz]ed\b", re.I)),
    ("suspicious", re.compile(r"\b(suspicious|don'?t recognise|do not recognise|misused|not\s+mine)\b", re.I)),
]

_AMOUNT_RE = re.compile(
    r"(?:₹|INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s*(?:INR|rupees)", re.I
)
_TXN_RE = re.compile(r"\bTXN-[\w-]+\b")
_LOCATION_RE = re.compile(r"\bin\s+([A-Z][a-zA-Z]+)\b")


class FakeGenAIModel:
    backend = "fake"
    text_model = "fake-text-1"
    embed_model = "fake-embed-1"
    dim = 512

    def __init__(
        self,
        *,
        available: bool = True,
        scripted_response: str | None = None,
    ) -> None:
        self._available = available
        self._scripted = scripted_response

    def generate(self, prompt: str, *, system: str | None = None) -> ModelResult:
        if not self._available:
            return ModelResult(
                ModelStatus.UNAVAILABLE, None, self.text_model, self.backend,
                "fake model configured unavailable",
            )
        if self._scripted is not None:
            text = self._scripted
        elif system and "narrative paragraph" in system:
            text = json.dumps(self._narrative(prompt))
        else:
            text = json.dumps(self._extract(prompt))
        return ModelResult(ModelStatus.OK, text, self.text_model, self.backend)

    def _narrative(self, prompt: str) -> dict:
        """Deterministic schema-valid narrative output: cites real allowed
        identifiers parsed from the prompt and mentions only what it cites."""
        allowed: list[str] = []
        for line in prompt.splitlines():
            if line.startswith("allowed identifiers:"):
                allowed = [
                    x.strip() for x in line.split(":", 1)[1].split(",") if x.strip()
                ]
                break
        cited = allowed[:2]
        if cited:
            narrative = (
                "The evidence for the case includes "
                + " and ".join(cited)
                + "; the details are in the structured checks and human "
                "review is required."
            )
        else:
            narrative = (
                "No evidence identifiers were available; the details are in "
                "the structured checks and human review is required."
            )
        return {"narrative": narrative, "cited_evidence_ids": cited}

    def embed(self, texts: list[str]) -> EmbedResult:
        if not self._available:
            return EmbedResult(
                ModelStatus.UNAVAILABLE, None, self.embed_model, self.backend,
                "fake model configured unavailable",
            )
        return EmbedResult(
            ModelStatus.OK,
            [self._embed_one(t) for t in texts],
            self.embed_model,
            self.backend,
        )

    # -- extraction -----------------------------------------------------

    def _extract(self, prompt: str) -> dict:
        complaint = self._complaint_from_prompt(prompt)
        category = next(
            (cat for cat, rx in _ALLEGATION_RULES if rx.search(complaint)), None
        )
        amount = currency = None
        m = _AMOUNT_RE.search(complaint)
        if m:
            amount = float((m.group(1) or m.group(2)).replace(",", ""))
            currency = "INR"
        txn = _TXN_RE.search(complaint)
        loc = _LOCATION_RE.search(complaint)
        return {
            "allegation_category": category,
            "facts": {
                "amount": amount,
                "currency": currency,
                "merchant": None,
                "transaction_id": txn.group(0) if txn else None,
                "location": loc.group(1) if loc else None,
                "channel": None,
                "incident_time": None,
            },
            "summary": complaint.strip()[:140],
        }

    @staticmethod
    def _complaint_from_prompt(prompt: str) -> str:
        start = prompt.find(BEGIN_MARKER)
        end = prompt.find(END_MARKER)
        if start != -1 and end != -1 and end > start:
            return prompt[start + len(BEGIN_MARKER):end]
        return prompt

    # -- embeddings -----------------------------------------------------

    @classmethod
    def _embed_one(cls, text: str) -> list[float]:
        vec = [0.0] * cls.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            idx = int.from_bytes(
                hashlib.sha256(tok.encode()).digest()[:4], "big"
            ) % cls.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec
