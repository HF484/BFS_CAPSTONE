"""FinTrust Dispute AI - HTTP API.

Routes stay thin: auth + request parsing here, all business logic in
app.services and app.evidence so non-HTTP frameworks can reuse it.
"""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status

from app.auth import Actor, get_current_actor, require_analyst, require_customer
from app.db import connect, init_db
from app.schemas import (
    AuditEventOut,
    CaseCreate,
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


@app.get("/cases/{case_id}", response_model=CaseOut)
def get_case(case_id: str, actor: Actor = Depends(get_current_actor)):
    with connect() as conn:
        try:
            row = cases.fetch_case_for_actor(conn, actor, case_id)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        return cases._to_out(row)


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
            return cases.review_case(conn, actor, case_id, payload)
        except cases.CaseNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "case not found")
        except cases.InvalidStateError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
