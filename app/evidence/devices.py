"""Device evidence: device recognition plus login/authentication evidence
and timestamps for the device associated with the disputed transaction
(falling back to the customer's registered device with no txn link).

Recognition and authentication are stored as explicit states
(recognized/unrecognized/unknown, confirmed/failed/not_confirmed/unknown)
rather than booleans so "unknown" is never conflated with "no".
"""

import sqlite3

from app.evidence.base import EvidenceResult
from app.schemas import EvidenceStatus


class DeviceEvidenceTool:
    name = "device"

    def fetch(self, conn: sqlite3.Connection, case: sqlite3.Row) -> EvidenceResult:
        try:
            row = conn.execute(
                """
                SELECT device_id, customer_id, txn_id, recognition,
                       auth_state, auth_method, last_login_at, txn_event_at
                FROM devices
                WHERE txn_id = ?
                   OR (customer_id = ? AND txn_id IS NULL)
                ORDER BY (txn_id = ?) DESC
                LIMIT 1
                """,
                (case["transaction_id"], case["customer_id"], case["transaction_id"]),
            ).fetchone()
        except sqlite3.Error:
            return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)

        if row is None:
            return EvidenceResult(status=EvidenceStatus.NOT_FOUND)

        return EvidenceResult(
            status=EvidenceStatus.FOUND,
            data={
                "device_id": row["device_id"],
                "recognition": row["recognition"],
                "auth_state": row["auth_state"],
                "auth_method": row["auth_method"],
                "last_login_at": row["last_login_at"],
                "txn_event_at": row["txn_event_at"],
            },
            source_ids=[row["device_id"]],
        )
