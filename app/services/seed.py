"""Synthetic seed data. Idempotent: skipped when the cases table is populated.

Every identifier below is fictional (see README.md for the full list).
"""

import sqlite3

POLICIES = [
    (
        "POL-UNAUTH-001-C1", "POL-UNAUTH-001",
        "Unauthorized Payment Handling", "1.2", "3.1",
        "If a customer disputes a card payment as unauthorized, verify "
        "device recognition and authentication evidence. Where "
        "authentication was not confirmed, the claim remains consistent "
        "with the customer's statement pending analyst review.",
        "unauthorized,payment,card,authentication,dispute",
    ),
    (
        "POL-DUP-002-C1", "POL-DUP-002",
        "Duplicate Payment Handling", "1.0", "4.2",
        "For a duplicate payment complaint, confirm whether a second "
        "transaction with the same merchant and amount exists. Two "
        "settled identical transactions are consistent with the "
        "customer's duplicate-billing claim.",
        "duplicate,payment,charged,twice,identical",
    ),
    (
        "POL-SUSP-003-C1", "POL-SUSP-003",
        "Suspicious Transfer Handling", "2.1", "5.1",
        "A transfer flagged as suspicious by the customer should be "
        "checked against the recorded beneficiary, channel, location and "
        "device evidence before escalation.",
        "suspicious,transfer,beneficiary,unusual,account",
    ),
    (
        "POL-AUTH-004-C1", "POL-AUTH-004",
        "Missing Authentication", "1.4", "2.3",
        "A transaction without confirmed authentication or on an "
        "unrecognized device cannot be treated as customer-initiated and "
        "must be routed for human review.",
        "authentication,missing,unconfirmed,device,unrecognized",
    ),
    (
        "POL-HR-005-C1", "POL-HR-005",
        "Human Review Routing", "1.0", "6.0",
        "Cases with contradictory, missing, or unavailable evidence are "
        "routed to a human analyst. The analyst records an approve or "
        "reject routing decision with a rationale; no automated refund, "
        "freeze, or fraud verdict is produced.",
        "review,escalation,human,analyst,routing",
    ),
]

TRANSACTIONS = [
    (
        "TXN-98765", "CUST-1024", 4500000, "INR", "online_card",
        "Skyline Electronics Mumbai", "2026-12-14T19:42:11+05:30",
        "settled", "Mumbai",
    ),
    (
        "TXN-55001", "CUST-2048", 129900, "INR", "upi",
        "GreenGrocers Pune", "2026-12-15T09:14:02+05:30",
        "settled", "Pune",
    ),
    (
        "TXN-55002", "CUST-2048", 129900, "INR", "upi",
        "GreenGrocers Pune", "2026-12-15T09:16:47+05:30",
        "settled", "Pune",
    ),
    (
        "TXN-77009", "CUST-3072", 875000, "INR", "netbanking",
        "Beneficiary R. Patel", "2026-12-16T22:03:55+05:30",
        "settled", "Delhi",
    ),
]

DEVICES = [
    # Device used for TXN-98765: unrecognized, authentication not confirmed.
    ("DEV-UNKNOWN-77", "CUST-1024", "TXN-98765", "unrecognized",
     "not_confirmed", "otp",
     "2026-12-14T19:40:02+05:30", "2026-12-14T19:42:11+05:30"),
    # CUST-2048's registered device (no txn link): recognized, confirmed.
    ("DEV-KNOWN-11", "CUST-2048", None, "recognized",
     "confirmed", "device_biometric",
     "2026-12-15T09:10:31+05:30", "2026-12-15T09:14:02+05:30"),
]

CUSTOMER_HISTORY = [
    # confirmed_txn_ids = transactions the customer previously verified as
    # legitimate. Both lists are fictional historical txns.
    ("CUST-1024", 1, '["BFS-FRD-0999"]', 2, '["TXN-88001", "TXN-88002"]'),
    ("CUST-2048", 0, "[]", 1, '["TXN-77001"]'),
]

CASES = [
    (
        "BFS-FRD-1001", "CUST-1024", "TXN-98765",
        "I did not make this card payment. I was in Bengaluru at the "
        "time and never authorised it.",
        "unauthorized", "Bengaluru", "OPEN", "2026-12-15T10:05:00+00:00",
    ),
    (
        "BFS-FRD-1002", "CUST-2048", "TXN-55001",
        "I was charged twice for the same purchase at GreenGrocers.",
        "duplicate", "Pune", "OPEN", "2026-12-16T08:30:00+00:00",
    ),
    (
        "BFS-FRD-1003", "CUST-3072", "TXN-77009",
        "I do not recognise this transfer and suspect my account was "
        "misused.",
        "suspicious", "Delhi", "OPEN", "2026-12-17T12:00:00+00:00",
    ),
]


def seed(conn: sqlite3.Connection) -> bool:
    """Insert demo data when the DB is empty. Returns True if seeded."""
    if conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]:
        return False
    conn.executemany(
        "INSERT INTO policies VALUES (?, ?, ?, ?, ?, ?, ?)", POLICIES
    )
    conn.executemany(
        "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        TRANSACTIONS,
    )
    conn.executemany(
        "INSERT INTO devices VALUES (?, ?, ?, ?, ?, ?, ?, ?)", DEVICES
    )
    conn.executemany(
        "INSERT INTO customer_history VALUES (?, ?, ?, ?, ?)", CUSTOMER_HISTORY
    )
    conn.executemany(
        "INSERT INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?)", CASES
    )
    conn.commit()
    return True


def seed_if_empty() -> bool:
    from app.db import connect, init_db

    init_db()
    with connect() as conn:
        return seed(conn)


if __name__ == "__main__":
    print("seeded" if seed_if_empty() else "already seeded")
