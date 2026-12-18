
from fastapi import APIRouter, HTTPException

from backend.app.schemas.uplift import UpliftPredictionRequest
from backend.app.services.uplift_service import predict_uplift


router = APIRouter(prefix="/uplift", tags=["Uplift Prediction"])

@router.post("/predict")
def predict_customer_uplift(request: UpliftPredictionRequest):
    """
    Estimate retention uplift for all available offers.
    """

    try:
        customer_data = request.model_dump()
        estimator = customer_data.pop("estimator")
        result = predict_uplift(customer_data=customer_data, estimator=estimator)

        return {
            "status": "success",
            "message": "Uplift prediction generated successfully",
            "data": result
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Uplift prediction failed: {str(error)}")
