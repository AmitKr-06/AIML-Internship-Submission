import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api import churn, uplift, campaign, experiment


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "healthy"
    assert data["application"] == "ChurnShield API"


def test_churn_prediction_endpoint(monkeypatch):
    def mock_predict(customer_data):
        return {
            "customer_id": customer_data.get("customer_id"),
            "churn_probability": 0.75,
            "threshold": 0.30,
            "predicted_churn": 1,
            "prediction": "Likely to Churn",
        }

    monkeypatch.setattr(churn, "predict_churn", mock_predict)

    payload = {
        "customer_id": "TEST001",
        "tenure": 12,
        "MonthlyCharges": 80.5,
        "TotalCharges": 966.0,
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }

    response = client.post("/churn/predict", json=payload)

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["customer_id"] == "TEST001"
    assert data["predicted_churn"] == 1
    assert data["churn_probability"] == 0.75


def test_churn_prediction_validation():
    response = client.post("/churn/predict", json={
            "customer_id": "TEST001",
            "tenure": -1,
        },
    )
    assert response.status_code == 422


def test_uplift_prediction_endpoint(monkeypatch):
    def mock_predict_uplift(customer_data, estimator):
        return {
            "customer_id": customer_data.get("customer_id"),
            "estimator": estimator,
            "uplift_by_offer": {
                "10% discount": 0.05,
                "20% discount": 0.12,
                "service upgrade": 0.20,
            },
            "best_offer": "service upgrade",
            "best_offer_uplift": 0.20,
        }

    monkeypatch.setattr(
        uplift,
        "predict_uplift",
        mock_predict_uplift,
    )

    payload = {
        "customer_id": "TEST002",
        "tenure": 24,
        "MonthlyCharges": 90.0,
        "TotalCharges": 2160.0,
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }

    response = client.post("/uplift/predict", json=payload)

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["estimator"] == "x_learner"
    assert data["best_offer"] == "service upgrade"
    assert data["best_offer_uplift"] == 0.20


def test_campaign_results_endpoint(monkeypatch):
    mock_results = [
        {
            "campaign_id": 1,
            "campaign_name": "Test Campaign",
            "performance": {
                "assigned_customers": 32,
                "total_cost_inr": 3200.0,
            },
        }
    ]

    monkeypatch.setattr(
        campaign,
        "get_campaign_results",
        lambda campaign_id=None: mock_results,
    )

    response = client.get("/campaign/results")

    assert response.status_code == 200
    assert response.json()["total_campaigns"] == 1


def test_experiment_list_endpoint(monkeypatch):
    mock_experiments = [
        {
            "experiment_id": 1,
            "experiment_name": "Test Experiment",
            "experiment_type": "pilot_multi_arm",
            "participant_count": 100,
            "result_count": 3,
        }
    ]

    monkeypatch.setattr(
        experiment,
        "get_experiments",
        lambda limit=50, offset=0: mock_experiments,
    )

    response = client.get("/experiments")

    assert response.status_code == 200
    assert response.json()["total_returned"] == 1
    assert response.json()["data"][0]["experiment_id"] == 1


def test_experiment_detail_endpoint(monkeypatch):
    mock_experiment = {
        "experiment_id": 1,
        "experiment_name": "Test Experiment",
        "experiment_type": "pilot_multi_arm",
        "participant_count": 100,
        "result_count": 3,
    }

    monkeypatch.setattr(
        experiment,
        "get_experiment_by_id",
        lambda experiment_id: (
            mock_experiment if experiment_id == 1 else None
        ),
    )

    response = client.get("/experiments/1")

    assert response.status_code == 200
    assert response.json()["data"]["experiment_id"] == 1


def test_experiment_not_found(monkeypatch):
    monkeypatch.setattr(
        experiment,
        "get_experiment_by_id",
        lambda experiment_id: None,
    )

    response = client.get("/experiments/999999")

    assert response.status_code == 404


def test_experiment_participants_endpoint(monkeypatch):
    mock_participants = {
        "experiment_id": 1,
        "total_participants": 100,
        "limit": 2,
        "offset": 0,
        "participants": [
            {
                "participant_id": 1,
                "customer_id": "TEST001",
                "arm": "control",
                "retained": True,
            }
        ],
    }

    monkeypatch.setattr(
        experiment,
        "get_experiment_participants",
        lambda experiment_id, limit=100, offset=0: (
            mock_participants if experiment_id == 1 else None
        ),
    )

    response = client.get("/experiments/1/participants?limit=2")

    assert response.status_code == 200
    assert response.json()["data"]["total_participants"] == 100


def test_experiment_results_endpoint(monkeypatch):
    mock_results = {
        "experiment_id": 1,
        "total_results": 1,
        "results": [
            {
                "result_id": 1,
                "comparison": "10% discount vs control",
                "absolute_lift": 0.05,
            }
        ],
        "simulation_metrics_note": "Simulation truth only.",
    }

    monkeypatch.setattr(
        experiment,
        "get_experiment_results",
        lambda experiment_id: (
            mock_results if experiment_id == 1 else None
        ),
    )

    response = client.get("/experiments/1/results")

    assert response.status_code == 200
    assert response.json()["data"]["total_results"] == 1


def test_experiment_create_validation():
    response = client.post(
        "/experiments/create",
        json={
            "experiment_name": "Invalid Strategy Experiment",
            "experiment_type": "strategy_ab",
        },
    )

    assert response.status_code == 422
