"""Transaction evidence: amount, currency, channel, merchant/beneficiary,
timestamp, status and location for the disputed transaction."""

import sqlite3

from app.evidence.base import EvidenceResult
from app.schemas import EvidenceStatus


class TransactionEvidenceTool:
    name = "transaction"

    def fetch(self, conn: sqlite3.Connection, case: sqlite3.Row) -> EvidenceResult:
        try:
            row = conn.execute(
                """
                SELECT txn_id, customer_id, amount_minor, currency, channel,
                       merchant, txn_timestamp, status, location
                FROM transactions WHERE txn_id = ?
                """,
                (case["transaction_id"],),
            ).fetchone()
        except sqlite3.Error:
            return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)

        if row is None:
            return EvidenceResult(status=EvidenceStatus.NOT_FOUND)

        return EvidenceResult(
            status=EvidenceStatus.FOUND,
            data={
                "txn_id": row["txn_id"],
                "amount_minor": row["amount_minor"],
                "currency": row["currency"],
                "channel": row["channel"],
                "merchant": row["merchant"],
                "txn_timestamp": row["txn_timestamp"],
                "status": row["status"],
                "location": row["location"],
            },
            source_ids=[row["txn_id"]],
        )

    def find_duplicates(
        self, conn: sqlite3.Connection, case: sqlite3.Row
    ) -> EvidenceResult:
        """Other transactions by the same customer with the same amount and
        merchant -- used only for duplicate-payment allegations."""
        try:
            rows = conn.execute(
                """
                SELECT t.txn_id, t.amount_minor, t.currency, t.channel,
                       t.merchant, t.txn_timestamp, t.status, t.location
                FROM transactions t
                JOIN transactions ref
                  ON ref.txn_id = ?
                 AND t.customer_id = ref.customer_id
                 AND t.merchant = ref.merchant
                 AND t.amount_minor = ref.amount_minor
                 AND t.txn_id != ref.txn_id
                """,
                (case["transaction_id"],),
            ).fetchall()
        except sqlite3.Error:
            return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)

        if not rows:
            return EvidenceResult(status=EvidenceStatus.NOT_FOUND)

        return EvidenceResult(
            status=EvidenceStatus.FOUND,
            data={"duplicates": [dict(r) for r in rows]},
            source_ids=[r["txn_id"] for r in rows],
        )
