from fastapi import APIRouter, HTTPException, Query
from sqlalchemy.exc import IntegrityError

from backend.app.schemas.experiment import ExperimentCreateRequest
from backend.app.services.experiment_service import (create_experiment, get_experiments,get_experiment_by_id,
                                                    get_experiment_participants, get_experiment_results,
)

router = APIRouter(prefix="/experiments", tags=["Experiment Management"])


@router.post("/create", status_code=201)
def create_experiment_endpoint(request: ExperimentCreateRequest):
    try:
        result = create_experiment(request.model_dump())

        return {
            "status": "success",
            "message": "Experiment created successfully",
            "data": result,
        }

    except IntegrityError:
        raise HTTPException(status_code=409,
            detail=(
                "Experiment could not be created. Check whether "
                "the experiment name already exists or campaign_id is valid."
            ),
        )

    except Exception as error:
        raise HTTPException(status_code=500,
            detail=f"Experiment creation failed: {str(error)}",
        )


@router.get("")
def list_experiments_endpoint(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    try:
        results = get_experiments(limit=limit, offset=offset)

        return {
            "status": "success",
            "message": "Experiments retrieved successfully",
            "total_returned": len(results),
            "limit": limit,
            "offset": offset,
            "data": results,
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve experiments: {str(error)}")


@router.get("/{experiment_id}")
def get_experiment_endpoint(experiment_id: int):
    try:
        result = get_experiment_by_id(experiment_id)

        if result is None:
            raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

        return {
            "status": "success",
            "message": "Experiment retrieved successfully",
            "data": result,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve experiment: {str(error)}")


@router.get("/{experiment_id}/participants")
def get_experiment_participants_endpoint(
    experiment_id: int,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    try:
        result = get_experiment_participants(experiment_id=experiment_id, limit=limit, offset=offset)

        if result is None:
            raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

        return {
            "status": "success",
            "message": "Experiment participants retrieved successfully",
            "data": result,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve experiment participants: {str(error)}")


@router.get("/{experiment_id}/results")
def get_experiment_results_endpoint(experiment_id: int):
    try:
        result = get_experiment_results(experiment_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

        return {
            "status": "success",
            "message": "Experiment results retrieved successfully",
            "data": result,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve experiment results: {str(error)}")


