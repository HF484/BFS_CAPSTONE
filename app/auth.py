"""Demo bearer-token authentication.

Tokens come from the FINTRUST_TOKENS environment variable (see config.py).
There are three actors in the demo: customers (scoped to their own cases)
and analysts (all cases + review actions). No real auth -- synthetic only.
"""

from dataclasses import dataclass

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import load_tokens

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Actor:
    role: str  # "customer" | "analyst"
    subject_id: str


def get_current_actor(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> Actor:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing or malformed bearer token",
        )
    record = load_tokens().get(credentials.credentials)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid token",
        )
    return Actor(role=record.role, subject_id=record.subject_id)


def require_analyst(actor: Actor = Depends(get_current_actor)) -> Actor:
    if actor.role != "analyst":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="analyst role required",
        )
    return actor


def require_customer(actor: Actor = Depends(get_current_actor)) -> Actor:
    if actor.role != "customer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="customer role required",
        )
    return actor
