
from typing import Literal
from pydantic import Field
from backend.app.schemas.churn import ChurnPredictionRequest


class UpliftPredictionRequest(ChurnPredictionRequest):
    """
    Customer information and estimator selection
    required for retention uplift prediction.
    """

    estimator: Literal["x_learner", "two_model_lr"] = Field(default="x_learner", description="Uplift estimation method")
