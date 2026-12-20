"""Reconcile a complaint against all four evidence sources.

Every check describes whether the *customer's statement* is consistent
with the evidence found. A verdict of SUPPORTS/CONTRADICTS is about the
complaint, never a fraud verdict, and nothing here moves money or blocks
an account.
"""

import sqlite3

from app.auth import Actor
from app.evidence import (
    CustomerHistoryTool,
    DeviceEvidenceTool,
    EvidenceResult,
    EvidenceTool,
    PolicyLookupTool,
    TransactionEvidenceTool,
)
from app.schemas import (
    AllegationType,
    CheckVerdict,
    EvidenceStatus,
    PolicyCitation,
    ReconciliationCheck,
    ReconciliationReport,
)
from app.services import audit

_DEFAULT_TOOLS = (
    TransactionEvidenceTool(),
    DeviceEvidenceTool(),
    CustomerHistoryTool(),
    PolicyLookupTool(),
)


class EvidenceRegistry:
    """Injectable registry of the four evidence tools. Tests (or a future
    agent framework) can swap a tool for a stub to simulate an outage."""

    def __init__(self, tools: tuple[EvidenceTool, ...] | None = None) -> None:
        tools = tools or _DEFAULT_TOOLS
        self._tools = {t.name: t for t in tools}

    def get(self, name: str) -> EvidenceTool:
        return self._tools[name]


def _verdict_for(result: EvidenceResult) -> CheckVerdict:
    return {
        EvidenceStatus.FOUND: CheckVerdict.SUPPORTS,
        EvidenceStatus.NOT_FOUND: CheckVerdict.MISSING,
        EvidenceStatus.UNAVAILABLE: CheckVerdict.UNAVAILABLE,
    }[result.status]


def _fetch(
    conn: sqlite3.Connection,
    tool: EvidenceTool,
    case: sqlite3.Row,
    fetcher,
) -> EvidenceResult:
    """Run a tool defensively: an unexpected failure means UNAVAILABLE,
    never fabricated evidence."""
    try:
        return fetcher(conn, case)
    except Exception:
        return EvidenceResult(status=EvidenceStatus.UNAVAILABLE)


def reconcile(
    conn: sqlite3.Connection,
    actor: Actor,
    case: sqlite3.Row,
    registry: EvidenceRegistry | None = None,
) -> ReconciliationReport:
    registry = registry or EvidenceRegistry()
    fetched: dict[str, EvidenceResult] = {}

    for name in ("transaction", "device", "customer_history", "policy"):
        tool = registry.get(name)
        result = _fetch(conn, tool, case, tool.fetch)
        fetched[name] = result
        audit.record_event(
            conn,
            case["case_id"],
            actor,
            "evidence_accessed",
            {"tool": name, "status": str(result.status),
             "source_ids": result.source_ids},
        )

    txn = fetched["transaction"]
    device = fetched["device"]
    history = fetched["customer_history"]
    policy = fetched["policy"]

    citation = None
    if policy.status == EvidenceStatus.FOUND and policy.data:
        citation = PolicyCitation(
            doc_id=policy.data["doc_id"],
            version=policy.data["version"],
            section=policy.data["section"],
            chunk_id=policy.data["chunk_id"],
        )

    def check(claim: str, verdict: CheckVerdict,
              result: EvidenceResult | None) -> ReconciliationCheck:
        return ReconciliationCheck(
            claim_checked=claim,
            verdict=verdict,
            evidence=result.data if result else None,
            source_ids=result.source_ids if result else [],
            policy=citation,
        )

    checks: list[ReconciliationCheck] = []

    # 1. The disputed transaction exists at all.
    checks.append(check(
        "the disputed transaction exists in bank records",
        _verdict_for(txn),
        txn,
    ))

    # 2. Reported location vs recorded transaction location.
    location_mismatch = False
    if txn.status == EvidenceStatus.FOUND:
        same = (
            txn.data["location"].strip().lower()
            == case["customer_reported_location"].strip().lower()
        )
        location_mismatch = not same
        checks.append(check(
            "customer-reported location matches the transaction location",
            CheckVerdict.SUPPORTS if same else CheckVerdict.CONTRADICTS,
            txn,
        ))
    else:
        checks.append(check(
            "customer-reported location matches the transaction location",
            _verdict_for(txn),
            txn,
        ))

    # 3-4. Device recognition and authentication (not meaningful for a
    # duplicate-billing complaint).
    auth_relevant = case["allegation_type"] != str(AllegationType.duplicate)
    for claim, field in (
        ("the device used was recognized by the bank", "recognized"),
        ("the transaction was authenticated by the customer", "auth_confirmed"),
    ):
        if not auth_relevant:
            checks.append(check(claim, CheckVerdict.NOT_APPLICABLE, device))
        elif device.status == EvidenceStatus.FOUND:
            # Confirmed evidence runs against "I didn't make this"; absence
            # of it supports the customer's statement.
            checks.append(check(
                claim,
                CheckVerdict.CONTRADICTS if device.data[field] else CheckVerdict.SUPPORTS,
                device,
            ))
        else:
            checks.append(check(claim, _verdict_for(device), device))

    # 5. Customer history exists for context (prior disputes, verified
    # confirmations).
    checks.append(check(
        "customer dispute and confirmation history is on record",
        _verdict_for(history),
        history,
    ))

    # 6. Duplicate-payment claim: a second identical transaction.
    if case["allegation_type"] == str(AllegationType.duplicate):
        dup_tool = registry.get("transaction")
        dup = _fetch(conn, dup_tool, case,
                     getattr(dup_tool, "find_duplicates"))
        audit.record_event(
            conn,
            case["case_id"],
            actor,
            "evidence_accessed",
            {"tool": "transaction:duplicates", "status": str(dup.status),
             "source_ids": dup.source_ids},
        )
        checks.append(check(
            "a second identical transaction supports the duplicate claim",
            _verdict_for(dup),
            dup,
        ))
    else:
        checks.append(check(
            "a second identical transaction supports the duplicate claim",
            CheckVerdict.NOT_APPLICABLE,
            None,
        ))

    # 7. A governing policy exists for this allegation.
    checks.append(check(
        "a banking policy covers this allegation type",
        _verdict_for(policy),
        policy,
    ))

    audit.record_event(
        conn,
        case["case_id"],
        actor,
        "reconciliation_run",
        {"location_mismatch": location_mismatch,
         "checks": [c.claim_checked for c in checks]},
    )
    conn.commit()

    return ReconciliationReport(
        case_id=case["case_id"],
        location_mismatch=location_mismatch,
        checks=checks,
    )
