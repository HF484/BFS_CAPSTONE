"""Environment-backed configuration.

Tokens are supplied via the FINTRUST_TOKENS environment variable as a JSON
object mapping a bearer token string to {"role": "customer"|"analyst",
"id": "<subject id>"}. See .env.example.

Synthetic/demo only -- never put real credentials here.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_DB_PATH = str(Path(__file__).resolve().parent.parent / "fintrust.db")


@dataclass(frozen=True)
class TokenRecord:
    role: str  # "customer" | "analyst"
    subject_id: str


def get_db_path() -> str:
    return os.environ.get("FINTRUST_DB_PATH", DEFAULT_DB_PATH)


DEFAULT_CHECKPOINT_DB_PATH = str(
    Path(__file__).resolve().parent.parent / "checkpoints.db"
)


def get_checkpoint_db_path() -> str:
    """SQLite file backing the LangGraph investigation checkpointer."""
    return os.environ.get("FINTRUST_CHECKPOINT_DB_PATH", DEFAULT_CHECKPOINT_DB_PATH)


DEFAULT_ADK_SESSION_DB_PATH = str(
    Path(__file__).resolve().parent.parent / "adk_sessions.db"
)


def get_adk_session_db_url() -> str:
    """SQLAlchemy async URL for the ADK session store."""
    path = os.environ.get(
        "FINTRUST_ADK_SESSION_DB_PATH", DEFAULT_ADK_SESSION_DB_PATH
    )
    return f"sqlite+aiosqlite:///{path}"


def get_policy_search_method() -> str:
    """'rag' (default) or 'keyword' when explicitly configured."""
    return os.environ.get("POLICY_SEARCH_METHOD", "rag").strip().lower()


def get_rag_threshold() -> float:
    """Cosine-similarity floor for RAG policy retrieval."""
    return float(os.environ.get("POLICY_RAG_THRESHOLD", "0.6"))


def load_tokens() -> dict[str, TokenRecord]:
    raw = os.environ.get("FINTRUST_TOKENS", "")
    if not raw:
        return {}
    try:
        mapping = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    tokens: dict[str, TokenRecord] = {}
    for token, info in mapping.items():
        role = info.get("role")
        subject_id = info.get("id")
        if role in ("customer", "analyst") and isinstance(subject_id, str):
            tokens[token] = TokenRecord(role=role, subject_id=subject_id)
    return tokens
