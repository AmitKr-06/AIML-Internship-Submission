
from fastapi import FastAPI

from backend.app.api.churn import router as churn_router
from backend.app.api.uplift import router as uplift_router
from backend.app.api.campaign import router as campaign_router
from backend.app.api.experiment import router as experiment_router
from backend.app.api.customer import router as customer_router


app = FastAPI(
    title="ChurnShield API",
    description="Telecom Customer Churn Prediction and Retention Decisioning API",
    version="1.0.0",
)

# Register API routers
app.include_router(churn_router)
app.include_router(uplift_router)
app.include_router(campaign_router)
app.include_router(experiment_router)
app.include_router(customer_router)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "ChurnShield API",
        "version": "1.0.0",
    }
