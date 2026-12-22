"""FinTrust Dispute AI - HTTP API.

Routes stay thin: auth + request parsing here, all business logic in
app.services and app.evidence so non-HTTP frameworks can reuse it.
"""

import json
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status

from app.auth import Actor, get_current_actor, require_analyst, require_customer
from app.db import connect, init_db
from app.investigation import service as investigations
from app.investigation.models import (
    ComparisonOut,
    InvestigationCreate,
    InvestigationOut,
    InvestigationStartOut,
    ReviewResumePayload,
)
from app.schemas import (
    AuditEventOut,
    CaseCreate,
    CaseListItem,
    CaseOut,
    IntakeRecord,
    ReconciliationReport,
    ReviewCreate,
    ReviewOut,
)
from app.services import audit, cases, intake, reconciliation, seed


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    with connect() as conn:
        seed.seed(conn)
    yield


app = FastAPI(title="FinTrust Dispute AI", version="0.1.0", lifespan=lifespan)


@app.post("/cases", response_model=CaseOut, status_code=status.HTTP_201_CREATED)
def create_case(payload: CaseCreate, actor: Actor = Depends(require_customer)):
    with connect() as conn:
        return cases.create_case(conn, actor, payload)


@app.get("/cases", response_model=list[CaseListItem])
def list_cases(actor: Actor = Depends(require_analyst)):
    with connect() as conn:
        return cases.list_cases(conn, actor)


@app.get("/cases/mine", response_model=list[CaseListItem])
def list_my_cases(actor: Actor = Depends(require_customer)):
    """Customer-scoped index: only the caller's own cases."""
    with connect() as conn:
        return cases.list_my_cases(conn, actor)


@app.get("/cases/{case_id}", response_model=CaseOut)
def get_case(case_id: str, actor: Actor = Depends(get_current_actor)):
    with connect() as conn:
        try:
            row = cases.fetch_case_for_actor(conn, actor, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        return cases._to_out(row)


@app.post("/cases/{case_id}/compare", response_model=ComparisonOut)
def compare_case(case_id: str, actor: Actor = Depends(require_analyst)):
    """Comparison mode: runs both runtimes on the same case without the
    human-review gate -- no status change, no review record."""
    with connect() as conn:
        try:
            row = cases.fetch_case(conn, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        return investigations.compare_investigations(conn, actor, row)


@app.get("/cases/{case_id}/reconciliation", response_model=ReconciliationReport)
def get_reconciliation(case_id: str, actor: Actor = Depends(require_analyst)):
    with connect() as conn:
        try:
            row = cases.fetch_case(conn, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        return reconciliation.reconcile(conn, actor, row)


@app.post("/cases/{case_id}/intake", response_model=IntakeRecord)
def post_intake(case_id: str, actor: Actor = Depends(require_analyst)):
    with connect() as conn:
        try:
            row = cases.fetch_case(conn, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        try:
            return intake.run_intake(conn, actor, row)
        except intake.IntakeModelUnavailable as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc))
        except intake.IntakeInvalidOutput as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc))


@app.get("/cases/{case_id}/intake", response_model=IntakeRecord)
def get_intake(case_id: str, _: Actor = Depends(require_analyst)):
    with connect() as conn:
        try:
            cases.fetch_case(conn, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        record = intake.get_intake(conn, case_id)
        if record is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no intake result")
        return record


@app.get("/cases/{case_id}/audit", response_model=list[AuditEventOut])
def get_audit(case_id: str, _: Actor = Depends(require_analyst)):
    with connect() as conn:
        try:
            cases.fetch_case(conn, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        return audit.list_events(conn, case_id)


@app.post("/cases/{case_id}/submit-for-review", response_model=CaseOut)
def submit_for_review(case_id: str, actor: Actor = Depends(require_analyst)):
    with connect() as conn:
        try:
            return cases.submit_for_review(conn, actor, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        except cases.InvalidStateError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@app.post("/cases/{case_id}/review", response_model=ReviewOut)
def review_case(
    case_id: str,
    payload: ReviewCreate,
    actor: Actor = Depends(require_analyst),
):
    with connect() as conn:
        try:
            review = cases.review_case(conn, actor, case_id, payload)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        except cases.InvalidStateError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
        # The review decision is the only input that may resume a paused
        # investigation, and it is built from the validated review record
        # -- never from complaint text or model output.
        investigations.resume_after_review(
            conn,
            actor,
            case_id,
            ReviewResumePayload(
                decision=review.decision,
                analyst_id=review.analyst_id,
                rationale=review.rationale,
                reviewed_at=review.reviewed_at,
            ),
        )
        return review


@app.post(
    "/cases/{case_id}/investigations",
    response_model=InvestigationStartOut,
    status_code=status.HTTP_201_CREATED,
)
def start_investigation(
    case_id: str,
    payload: InvestigationCreate,
    actor: Actor = Depends(require_analyst),
):
    with connect() as conn:
        try:
            row = cases.fetch_case(conn, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        try:
            result, interrupt = investigations.start_investigation(
                conn, actor, row, payload.runtime
            )
        except investigations.InvestigationConflictError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
        except investigations.InvestigationError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))
        return InvestigationStartOut(
            run_id=result.run_id,
            case_id=result.case_id,
            runtime=result.runtime,
            status=result.status,
            interrupt=interrupt,
            result=result,
        )


def _investigation_out(row, result) -> InvestigationOut:
    return InvestigationOut(
        run_id=row["run_id"],
        case_id=row["case_id"],
        runtime=row["runtime"],
        status=row["status"],
        result=result,
        trace=json.loads(row["trace_json"] or "[]"),
        created_at=row["created_at"],
        completed_at=row["completed_at"],
    )


@app.get("/investigations/{run_id}", response_model=InvestigationOut)
def get_investigation(run_id: str, actor: Actor = Depends(require_analyst)):
    with connect() as conn:
        try:
            row, _ = investigations.get_investigation(conn, run_id)
        except investigations.InvestigationNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "investigation not found")
        # Automatic retry: if the analyst review exists but an earlier
        # resume failed, reading the investigation drives it forward.
        # Idempotent -- no effect when already completed or not reviewable.
        if row["status"] == "AWAITING_HUMAN_REVIEW":
            investigations.resume_investigation(conn, actor, run_id)
        row, result = investigations.get_investigation(conn, run_id)
        return _investigation_out(row, result)


@app.post("/investigations/{run_id}/resume", response_model=InvestigationOut)
def resume_investigation(run_id: str, actor: Actor = Depends(require_analyst)):
    with connect() as conn:
        try:
            row, _ = investigations.get_investigation(conn, run_id)
        except investigations.InvestigationNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "investigation not found")
        if row["status"] == "AWAITING_HUMAN_REVIEW" and (
            investigations.latest_review(conn, row["case_id"]) is None
        ):
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                "no analyst review exists for this case yet; the review "
                "endpoint is the only way to provide the decision",
            )
        row, result, _ = investigations.resume_investigation(conn, actor, run_id)
        return _investigation_out(row, result)
