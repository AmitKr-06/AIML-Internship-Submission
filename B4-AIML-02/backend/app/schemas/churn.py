
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ChurnPredictionRequest(BaseModel):
    """Customer information required for churn prediction."""

    customer_id: Optional[str] = None

    # Numeric features
    tenure: int = Field(ge=0, le=100)
    MonthlyCharges: float = Field(ge=0, le=200)
    TotalCharges: float = Field(ge=0, le=20000)

    # Categorical features
    SeniorCitizen: Literal["No", "Yes"]
    Partner: Literal["No", "Yes"]
    Dependents: Literal["No", "Yes"]
    MultipleLines: Literal["No", "Yes", "No phone service"]
    InternetService: Literal["DSL","Fiber optic","No"]
    OnlineSecurity: Literal["No", "Yes", "No internet service"]
    OnlineBackup: Literal["No", "Yes", "No internet service"]
    DeviceProtection: Literal["No", "Yes", "No internet service"]
    TechSupport: Literal["No", "Yes", "No internet service"]
    StreamingTV: Literal["No", "Yes", "No internet service"]
    StreamingMovies: Literal["No", "Yes", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["No", "Yes"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
