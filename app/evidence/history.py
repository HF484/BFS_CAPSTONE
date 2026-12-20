"""Customer history evidence: prior disputes and verified confirmations."""

import json
import sqlite3

from app.evidence.base import EvidenceResult
from app.schemas import EvidenceStatus


class CustomerHistoryTool:
    name = "customer_history"

    def fetch(self, conn: sqlite3.Connection, case: sqlite3.Row) -> EvidenceResult:
        try:
            row = conn.execute(
                """
                SELECT customer_id, prior_dispute_count, prior_dispute_ids,
                       verified_confirmation_count, confirmed_txn_ids
                FROM customer_history WHERE customer_id = ?
                """,
                (case["customer_id"],),
            ).fetchone()
        except sqlite3.Error:
            return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)

        if row is None:
            return EvidenceResult(status=EvidenceStatus.NOT_FOUND)

        return EvidenceResult(
            status=EvidenceStatus.FOUND,
            data={
                "prior_dispute_count": row["prior_dispute_count"],
                "prior_dispute_ids": json.loads(row["prior_dispute_ids"]),
                "verified_confirmation_count": row["verified_confirmation_count"],
                "confirmed_txn_ids": json.loads(row["confirmed_txn_ids"]),
            },
            source_ids=[row["customer_id"]],
        )
