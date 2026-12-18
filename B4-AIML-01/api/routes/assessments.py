"""
Assessment endpoints:
  POST /api/v1/claims/{id}/assess        run the pipeline on a stored image and save the result as a NEW assessment
  GET  /api/v1/claims/{id}/assessment    the latest assessment of the claim
  GET  /api/v1/claims/{id}/assessments   the full history, newest first
  GET  /api/v1/assessments/{id}          one assessment
An earlier assessment is never changed or deleted: every run adds a row.

Access: reads need a valid bearer token (any active role); running an assessment needs admin or adjuster.
"""
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from api.db import crud
from api.db.models import Assessment
from api.deps import get_actor, get_current_user, get_db, run_pipeline, stored_image_path
from api.schemas import AssessIn, AssessmentRecord
from src.logger import get_logger
from src.schemas.assessment import ErrorResponse

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1", tags=["assessments"])


# Database row -> response model.
def _record(a: Assessment) -> AssessmentRecord:
    return AssessmentRecord(assessment_id=a.assessment_id, claim_id=a.claim_id, image_id=a.image_id,
                            created_at=a.created_at, result=a.result)


@router.post("/claims/{claim_id}/assess", response_model=AssessmentRecord, responses={500: {"model": ErrorResponse}})
def assess_claim(claim_id: str, request: Request, body: Optional[AssessIn] = None,
                 db: Session = Depends(get_db), actor: str = Depends(get_actor)):
    if crud.get_claim(db, claim_id) is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    image = crud.get_image(db, body.image_id) if body and body.image_id else crud.latest_image(db, claim_id)
    if image is None or image.claim_id != claim_id:                    # also stops an image of another claim
        raise HTTPException(status_code=404, detail="No such image for this claim")
    path = stored_image_path(request.app, image.storage_path)
    if not path.exists():
        raise HTTPException(status_code=409, detail="The stored image file is missing")

    result = run_pipeline(request.app, path.read_bytes())
    result["image"] = image.original_filename
    assessment = crud.save_assessment(db, image, result, actor=actor)    # errors are stored too, as status "error"

    if result["status"] == "error":
        logger.error("claim=%s assessment failed: %s", claim_id, result["message"])
        return JSONResponse(status_code=500, content=ErrorResponse.model_validate(result).model_dump(by_alias=True))
    return _record(assessment)


@router.get("/claims/{claim_id}/assessment", response_model=AssessmentRecord,
            dependencies=[Depends(get_current_user)])
def latest_assessment(claim_id: str, db: Session = Depends(get_db)):
    history = crud.list_assessments(db, claim_id)
    if not history:
        raise HTTPException(status_code=404, detail="No assessment for this claim yet")
    return _record(history[0])


@router.get("/claims/{claim_id}/assessments", response_model=List[AssessmentRecord],
            dependencies=[Depends(get_current_user)])
def assessment_history(claim_id: str, db: Session = Depends(get_db)):
    if crud.get_claim(db, claim_id) is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    return [_record(a) for a in crud.list_assessments(db, claim_id)]


@router.get("/assessments/{assessment_id}", response_model=AssessmentRecord,
            dependencies=[Depends(get_current_user)])
def read_assessment(assessment_id: str, db: Session = Depends(get_db)):
    assessment = crud.get_assessment(db, assessment_id)
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return _record(assessment)