import json
import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

TOKENS = {
    "cust-token-1024": {"role": "customer", "id": "CUST-1024"},
    "cust-token-2048": {"role": "customer", "id": "CUST-2048"},
    "cust-token-3072": {"role": "customer", "id": "CUST-3072"},
    "analyst-token-001": {"role": "analyst", "id": "ANALYST-001"},
}

CUSTOMER = {"Authorization": "Bearer cust-token-1024"}
CUSTOMER_2 = {"Authorization": "Bearer cust-token-2048"}
CUSTOMER_3 = {"Authorization": "Bearer cust-token-3072"}
ANALYST = {"Authorization": "Bearer analyst-token-001"}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("FINTRUST_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("FINTRUST_TOKENS", json.dumps(TOKENS))
    # Offline-safe defaults; specific tests override as needed.
    monkeypatch.setenv("POLICY_SEARCH_METHOD", "keyword")
    monkeypatch.setenv("GENAI_BACKEND", "fake")
    return tmp_path / "test.db"


@pytest.fixture()
def db_conn(env):
    from app.db import connect, init_db
    from app.services import seed

    init_db()
    conn = connect()
    seed.seed(conn)
    yield conn
    conn.close()


@pytest.fixture()
def client(env):
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
