"""
Claim endpoints:
  POST   /api/v1/claims                                 create a claim
  GET    /api/v1/claims                                 list claims (newest first)
  GET    /api/v1/claims/{id}                            read a claim
  POST   /api/v1/claims/{id}/images                     upload an image
  GET    /api/v1/claims/{id}/images/{image_id}/file     serve the stored image
  GET    /api/v1/claims/{id}/fraud-signals              reused-photo rules
  POST   /api/v1/claims/{id}/fraud-screenings           run fraud-risk inference
  GET    /api/v1/claims/{id}/fraud-screenings           retrieve screening history
  GET    /api/v1/claims/{id}/fraud-screenings/latest    retrieve latest screening

An uploaded image is checked with the same validator as the pipeline.
A bad image is refused (422) and nothing is stored.

The file is saved under UPLOAD_DIR/<claim_id>/<sha256>.<ext>.
The filename is built from the hash, never from the upload.
The database stores that path relative to UPLOAD_DIR.

Fraud probability is an investigation-prioritisation signal only.
It cannot automatically approve or reject a claim.

Access: every endpoint needs a valid bearer token. Reads are open to all active roles
(admin, adjuster, viewer); writes need admin or adjuster (get_actor).
"""
import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import List
from datetime import timedelta, timezone

import imagehash
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.db import crud
from api.deps import get_actor, get_current_user, get_db, read_limited, stored_image_path
from api.schemas import (
    ClaimCreate,
    ClaimOut,
    FraudMetadataIn,
    FraudScreeningHistoryOut,
    FraudScreeningOut,
    FraudScreeningRecord,
    FraudSignalOut,
    ImageOut,
)
from src.exception import ValidationError
from src.data_ingestion.image_validator import load_rgb_image, validate_image
from src.fraud.inference import predict_fraud_risk
from src.fraud.rule_engine import FraudRuleConfig, StoredImage, screen_claim

router = APIRouter(prefix="/api/v1/claims", tags=["claims"])

# File extension for each format accepted by the validator.
EXTENSIONS = {
    "JPEG": "jpg",
    "MPO": "jpg",
    "PNG": "png",
    "WEBP": "webp",
    "BMP": "bmp",
}

# Content types used when serving stored images.
MEDIA_TYPES = {
    "jpg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "bmp": "image/bmp",
}


@router.post("", response_model=ClaimOut, status_code=201)
def create_claim(
    body: ClaimCreate,
    db: Session = Depends(get_db),
    actor: str = Depends(get_actor),
):
    try:
        return crud.create_claim(
            db,
            actor,
            body.claim_number,
            body.customer_reference,
            body.vehicle_details,
            incident_at=body.incident_at,
            reported_at=body.reported_at,
            incident_latitude=body.incident_latitude,
            incident_longitude=body.incident_longitude,
        )
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="A claim with this claim_number already exists",
        )


# Newest first; used by the dashboard.
@router.get(
    "",
    response_model=List[ClaimOut],
    dependencies=[Depends(get_current_user)],
)
def list_claims(
    db: Session = Depends(get_db),
    limit: int = 100,
    offset: int = 0,
):
    return crud.list_claims(
        db,
        limit=min(max(limit, 1), 500),
        offset=max(offset, 0),
    )


@router.get(
    "/{claim_id}",
    response_model=ClaimOut,
    dependencies=[Depends(get_current_user)],
)
def read_claim(
    claim_id: str,
    db: Session = Depends(get_db),
):
    claim = crud.get_claim(db, claim_id)

    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    return claim


@router.post(
    "/{claim_id}/images",
    response_model=ImageOut,
    status_code=201,
)
def upload_image(
    claim_id: str,
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    actor: str = Depends(get_actor),
):
    if crud.get_claim(db, claim_id) is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    data = read_limited(file, request.app.state.max_bytes)

    check = validate_image(data)

    if not check.valid:
        raise HTTPException(
            status_code=422,
            detail={
                "reason_code": check.reason_code,
                "message": check.message,
            },
        )

    sha256 = hashlib.sha256(data).hexdigest()

    if crud.find_image(db, claim_id, sha256) is not None:
        raise HTTPException(
            status_code=409,
            detail="This image was already uploaded to this claim",
        )

    relative = f"{claim_id}/{sha256}.{EXTENSIONS[check.format]}"
    path = stored_image_path(request.app, relative)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    phash = str(imagehash.phash(load_rgb_image(data)))

    return crud.add_image(
        db,
        actor,
        claim_id,
        relative,
        Path(file.filename or "upload").name[:200],
        sha256,
        len(data),
        check.width,
        check.height,
        phash,
    )


# Serves a stored image. It must belong to the claim in the URL.
@router.get(
    "/{claim_id}/images/{image_id}/file",
    dependencies=[Depends(get_current_user)],
)
def image_file(
    claim_id: str,
    image_id: str,
    request: Request,
    db: Session = Depends(get_db),
):
    image = crud.get_image(db, image_id)

    if image is None or image.claim_id != claim_id:
        raise HTTPException(status_code=404, detail="Image not found")

    path = stored_image_path(request.app, image.storage_path)

    if not path.is_file():
        raise HTTPException(status_code=404, detail="Image file not found")

    media_type = MEDIA_TYPES.get(path.suffix.lstrip(".").lower())

    if media_type is None:
        raise HTTPException(status_code=404, detail="Unsupported image format")

    return FileResponse(
        path,
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
        },
    )


# Runs reused-photo rules against images from every other claim.
# These signals are independent of the ML fraud probability.

@router.get(
    "/{claim_id}/fraud-signals",
    response_model=FraudScreeningOut,
    dependencies=[Depends(get_current_user)],
)
def fraud_signals(
    claim_id: str,
    db: Session = Depends(get_db),
):
    claim = crud.get_claim(db, claim_id)

    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    def stored(image):
        return StoredImage(
            image.claim_id,
            image.image_id,
            image.sha256,
            image.phash,
        )

    # Keep rule thresholds centralized and configurable.
    rule_config = FraudRuleConfig()

    # Normalize the claim creation time for the database window.
    current_created_at = claim.created_at

    if current_created_at is not None:
        if current_created_at.tzinfo is None:
            current_created_at = current_created_at.replace(
                tzinfo=timezone.utc
            )
        else:
            current_created_at = current_created_at.astimezone(
                timezone.utc
            )

    # Count previous claims for this customer in the configured window.
    window_start = (
        current_created_at
        - timedelta(days=rule_config.frequency_window_days)
        if current_created_at is not None
        else None
    )

    prior_claim_count = crud.count_prior_customer_claims(
        db=db,
        customer_reference=claim.customer_reference,
        current_claim_id=claim.claim_id,
        window_start=window_start,
        current_created_at=current_created_at,
    )

    # Image reuse and event-based rules are evaluated together.
    screening = screen_claim(
        [stored(image) for image in claim.images],
        [
            stored(image)
            for image in crud.list_other_images(db, claim_id)
        ],
        incident_at=claim.incident_at,
        reported_at=claim.reported_at,
        created_at=claim.created_at,
        customer_reference=claim.customer_reference,
        prior_claim_count=prior_claim_count,
        config=rule_config,
    )

    return FraudScreeningOut(
        claim_id=claim_id,
        status=screening.status,
        note=screening.note,
        signals=[
            FraudSignalOut(
                rule=signal.rule,
                description=signal.description,
                evidence=signal.evidence,
            )
            for signal in screening.signals
        ],
    )

# Runs fraud inference and saves metadata, result and audit entries
# in one database transaction.
@router.post(
    "/{claim_id}/fraud-screenings",
    response_model=FraudScreeningRecord,
    status_code=201,
)
def create_fraud_screening(
    claim_id: str,
    metadata: FraudMetadataIn,
    actor: str = Depends(get_actor),
    db: Session = Depends(get_db),
):
    claim = crud.get_claim(db, claim_id)

    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    raw_metadata = metadata.model_dump()

    try:
        fraud_result = predict_fraud_risk(raw_metadata)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result_data = asdict(fraud_result)

    try:
        _, screening = crud.save_fraud_submission(
            db,
            actor,
            claim_id,
            raw_metadata,
            result_data,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return screening


# Returns all fraud-screening runs, newest first.
@router.get(
    "/{claim_id}/fraud-screenings",
    response_model=FraudScreeningHistoryOut,
    dependencies=[Depends(get_current_user)],
)
def fraud_screening_history(
    claim_id: str,
    db: Session = Depends(get_db),
):
    claim = crud.get_claim(db, claim_id)

    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    screenings = crud.list_fraud_screenings(db, claim_id)

    return FraudScreeningHistoryOut(
        claim_id=claim_id,
        screenings=screenings,
    )


# Returns the latest fraud-screening run.
@router.get(
    "/{claim_id}/fraud-screenings/latest",
    response_model=FraudScreeningRecord,
    dependencies=[Depends(get_current_user)],
)
def latest_fraud_screening(
    claim_id: str,
    db: Session = Depends(get_db),
):
    claim = crud.get_claim(db, claim_id)

    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    screening = crud.get_fraud_screening(db, claim_id)

    if screening is None:
        raise HTTPException(
            status_code=404,
            detail="No fraud screening found for this claim",
        )

    return screening