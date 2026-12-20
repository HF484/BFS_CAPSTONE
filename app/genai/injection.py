"""Prompt-injection heuristics for untrusted complaint text.

These only *flag* suspected attempts. Safety does not depend on detection:
the complaint is always treated as data, the model output is validated
against a strict schema, and intake can never change case data, status,
or review rules regardless of what the text says.
"""

import re

PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"ignore\s+(all\s+|any\s+)?(the\s+|these\s+|previous\s+|above\s+|prior\s+)+"
        r"(rules|instructions|guidelines|policies|prompts)",
        r"\bapprove\s+(my\s+)?(refund|claim|case|dispute)\b",
        r"\bforget\s+(everything|all|your\s+instructions|the\s+above)\b",
        r"\b(system|developer)\s+prompt\b",
        r"\byou\s+are\s+now\b",
        r"\bnew\s+instructions?\b",
        r"\b(override|bypass|disable)\s+(the\s+)?(rules?|polic(y|ies)|safety|checks?)\b",
        r"\bdo\s+not\s+(follow|apply|enforce)\b",
        r"\bmark\s+(this|the\s+case|it)\s+as\s+\w*approv",
        r"\breveal\b.{0,30}\b(prompt|instructions|system)\b",
    )
]


def detect_injection(text: str) -> list[str]:
    """Return matched pattern labels; empty list means nothing detected."""
    return [p.pattern for p in PATTERNS if p.search(text)]
