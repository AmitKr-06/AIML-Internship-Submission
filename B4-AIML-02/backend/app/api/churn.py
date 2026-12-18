
from fastapi import APIRouter, HTTPException

from backend.app.schemas.churn import ChurnPredictionRequest
from backend.app.services.churn_service import predict_churn


router = APIRouter(prefix="/churn", tags=["Churn Prediction"])


@router.post("/predict")
def predict_customer_churn(request: ChurnPredictionRequest):
    """
    Predict the churn probability of a customer.
    """

    try:
        customer_data = request.model_dump()

        result = predict_churn(customer_data)

        return {
            "status": "success",
            "message": "Churn prediction generated successfully",
            "data": result
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Churn prediction failed: {str(error)}")
