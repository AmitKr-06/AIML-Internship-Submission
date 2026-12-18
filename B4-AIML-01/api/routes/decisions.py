"""
Adjuster decisions:
  POST /api/v1/assessments/{id}/review    record a decision (approve, reject, escalate, request_more_info), optional override
  GET  /api/v1/assessments/{id}/reviews   all decisions on an assessment
The decision and any override are stored next to the assessment. The model output is never changed.

Access: reading reviews needs a valid bearer token (any active role); recording a decision needs admin or adjuster.
"""
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from api.db import crud
from api.deps import get_actor, get_current_user, get_db
from api.schemas import ReviewIn, ReviewOut

router = APIRouter(prefix="/api/v1/assessments", tags=["decisions"])


@router.post("/{assessment_id}/review", response_model=ReviewOut, status_code=201)
def add_review(assessment_id: str, body: ReviewIn, db: Session = Depends(get_db), actor: str = Depends(get_actor)):
    assessment = crud.get_assessment(db, assessment_id)
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    if assessment.status != "ok":
        raise HTTPException(status_code=409, detail="A failed assessment cannot be reviewed; run it again")
    try:
        return crud.add_review(db, actor, assessment_id, **body.model_dump())
    except ValueError as e:                                              # for example an override without a reason
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/{assessment_id}/reviews", response_model=List[ReviewOut],
            dependencies=[Depends(get_current_user)])
def list_reviews(assessment_id: str, db: Session = Depends(get_db)):
    if crud.get_assessment(db, assessment_id) is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return crud.list_reviews(db, assessment_id)