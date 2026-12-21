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

def _default_tools() -> tuple[EvidenceTool, ...]:
    """Built per call so POLICY_SEARCH_METHOD / GENAI_BACKEND env changes
    take effect without restarting."""
    return (
        TransactionEvidenceTool(),
        DeviceEvidenceTool(),
        CustomerHistoryTool(),
        PolicyLookupTool(),
    )


class EvidenceRegistry:
    """Injectable registry of the four evidence tools. Tests (or a future
    agent framework) can swap a tool for a stub to simulate an outage."""

    def __init__(self, tools: tuple[EvidenceTool, ...] | None = None) -> None:
        tools = tools or _default_tools()
        self._tools = {t.name: t for t in tools}

    def get(self, name: str) -> EvidenceTool:
        return self._tools[name]


def _absent(result: EvidenceResult) -> CheckVerdict | None:
    """Verdict when the source produced nothing to evaluate."""
    return {
        EvidenceStatus.NOT_FOUND: CheckVerdict.MISSING,
        EvidenceStatus.UNAVAILABLE: CheckVerdict.UNAVAILABLE,
    }.get(result.status)


# Every claim is phrased as the customer's statement being checked, so the
# verdict reads correctly (SUPPORTS = evidence consistent with the claim).
_STATEMENTS = {
    "unauthorized": "Customer says they did not make this payment",
    "duplicate": "Customer says they were charged twice for the same payment",
    "suspicious": "Customer says they do not recognise this transfer",
}
_DEFAULT_STATEMENT = "Customer says this transaction is problematic"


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


def fetch_tool(
    conn: sqlite3.Connection,
    actor: Actor,
    case,
    registry: EvidenceRegistry,
    name: str,
) -> EvidenceResult:
    """Fetch one evidence source and audit the access. Shared by the
    reconciliation endpoint and the investigation runtimes so evidence
    access is audited exactly once per tool per execution."""
    tool = registry.get(name)
    result = _fetch(conn, tool, case, tool.fetch)
    detail = {
        "tool": name,
        "status": str(result.status),
        "source_ids": result.source_ids,
    }
    if result.data:
        for key in ("retrieval_method", "score", "top_score"):
            if key in result.data:
                detail[key] = result.data[key]
    audit.record_event(conn, case["case_id"], actor, "evidence_accessed", detail)
    return result


def fetch_duplicate_evidence(
    conn: sqlite3.Connection,
    actor: Actor,
    case,
    registry: EvidenceRegistry,
) -> EvidenceResult:
    dup_tool = registry.get("transaction")
    dup = _fetch(conn, dup_tool, case, getattr(dup_tool, "find_duplicates"))
    audit.record_event(
        conn,
        case["case_id"],
        actor,
        "evidence_accessed",
        {"tool": "transaction:duplicates", "status": str(dup.status),
         "source_ids": dup.source_ids},
    )
    return dup


def evaluate_checks(
    case,
    txn: EvidenceResult,
    device: EvidenceResult,
    history: EvidenceResult,
    policy: EvidenceResult,
    dup: EvidenceResult | None,
) -> tuple[list[ReconciliationCheck], bool]:
    """Pure verdict logic shared by the reconciliation endpoint and the
    investigation runtimes. No database access, no audit writes.

    Every check describes whether the *customer's statement* is consistent
    with the evidence found -- never a fraud verdict."""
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

    statement = _STATEMENTS.get(case["allegation_type"], _DEFAULT_STATEMENT)
    checks: list[ReconciliationCheck] = []

    # 1. The transaction record itself neither supports nor contradicts
    # the customer's statement -- it is context.
    checks.append(check(
        f"{statement}: transaction record",
        CheckVerdict.INFORMATIONAL
        if txn.status == EvidenceStatus.FOUND else _absent(txn),
        txn,
    ))

    # 2. Location evidence is informational; the mismatch is reported as
    # a separate top-level indicator, not via the verdict.
    location_mismatch = False
    reported_loc = (case["customer_reported_location"] or "").strip()
    if txn.status == EvidenceStatus.FOUND:
        recorded_loc = (txn.data.get("location") or "").strip()
        if reported_loc and recorded_loc:
            location_verdict = CheckVerdict.INFORMATIONAL
            location_mismatch = recorded_loc.lower() != reported_loc.lower()
        else:
            location_verdict = CheckVerdict.MISSING
    else:
        location_verdict = _absent(txn)
    checks.append(check(
        f"Customer says they were in {case['customer_reported_location']}: "
        "transaction location",
        location_verdict,
        txn,
    ))

    # 3-4. Device recognition and authentication are stored as explicit
    # states; neither is meaningful for a duplicate-billing complaint.
    auth_relevant = case["allegation_type"] != str(AllegationType.duplicate)
    if not auth_relevant:
        for label in ("device recognition", "authentication"):
            checks.append(check(
                f"{statement}: {label}", CheckVerdict.NOT_APPLICABLE, device
            ))
    else:
        if device.status == EvidenceStatus.FOUND:
            device_verdict = {
                "unrecognized": CheckVerdict.SUPPORTS,
                "recognized": CheckVerdict.CONTRADICTS,
            }.get(device.data.get("recognition"), CheckVerdict.MISSING)
            auth_verdict = {
                "failed": CheckVerdict.SUPPORTS,
                "confirmed": CheckVerdict.CONTRADICTS,
            }.get(device.data.get("auth_state"), CheckVerdict.MISSING)
        else:
            device_verdict = auth_verdict = _absent(device)
        checks.append(check(
            f"{statement}: device recognition", device_verdict, device
        ))
        checks.append(check(
            f"{statement}: authentication", auth_verdict, device
        ))

    # 5. A prior verified confirmation of *this* transaction contradicts
    # the statement; any other history is context, not corroboration.
    if history.status == EvidenceStatus.FOUND:
        confirmed = history.data.get("confirmed_txn_ids") or []
        history_verdict = (
            CheckVerdict.CONTRADICTS
            if case["transaction_id"] in confirmed
            else CheckVerdict.INFORMATIONAL
        )
    else:
        history_verdict = _absent(history)
    checks.append(check(
        f"{statement}: dispute history and prior confirmations",
        history_verdict,
        history,
    ))

    # 6. Duplicate-payment claim: a second identical transaction.
    if case["allegation_type"] == str(AllegationType.duplicate):
        assert dup is not None  # callers must fetch duplicates for these
        checks.append(check(
            f"{statement}: duplicate transaction",
            CheckVerdict.SUPPORTS
            if dup.status == EvidenceStatus.FOUND else _absent(dup),
            dup,
        ))
    else:
        checks.append(check(
            f"{statement}: duplicate transaction",
            CheckVerdict.NOT_APPLICABLE,
            None,
        ))

    # 7. A governing policy is context for the reviewer, cited when found.
    checks.append(check(
        f"{statement}: governing banking policy",
        CheckVerdict.INFORMATIONAL
        if policy.status == EvidenceStatus.FOUND else _absent(policy),
        policy,
    ))

    return checks, location_mismatch


def reconcile(
    conn: sqlite3.Connection,
    actor: Actor,
    case: sqlite3.Row,
    registry: EvidenceRegistry | None = None,
) -> ReconciliationReport:
    registry = registry or EvidenceRegistry()
    txn = fetch_tool(conn, actor, case, registry, "transaction")
    device = fetch_tool(conn, actor, case, registry, "device")
    history = fetch_tool(conn, actor, case, registry, "customer_history")
    policy = fetch_tool(conn, actor, case, registry, "policy")
    dup = None
    if case["allegation_type"] == str(AllegationType.duplicate):
        dup = fetch_duplicate_evidence(conn, actor, case, registry)

    checks, location_mismatch = evaluate_checks(
        case, txn, device, history, policy, dup
    )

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
