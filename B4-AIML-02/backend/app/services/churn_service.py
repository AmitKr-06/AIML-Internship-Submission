
from functools import lru_cache

import pandas as pd

from src.config import get_prediction_export_config
from src.utils import load_object


@lru_cache(maxsize=1)
def load_churn_model():
    """
    Load the existing trained churn prediction pipeline.
    The model is loaded only once during the application lifecycle.
    """
    config = get_prediction_export_config()
    model = load_object(config.model_path)

    return model, config


def predict_churn(customer_data: dict) -> dict:
    """
    Generate a churn prediction for one customer.
    """

    # Load the existing model and its configuration
    model, config = load_churn_model()

    # Keep only the features required by the trained model
    input_data = {
        feature: customer_data[feature]
        for feature in config.features
    }

    # Create DataFrame in the exact training feature order
    input_df = pd.DataFrame([input_data], columns=config.features)

    # Generate churn probability
    churn_probability = float(model.predict_proba(input_df)[0][1])

    # Use the threshold configured for the existing model
    threshold = float(config.threshold)

    # Convert probability into a binary prediction
    predicted_churn = int(churn_probability >= threshold)

    # Return prediction results
    return {
        "customer_id": customer_data.get("customer_id"),
        "churn_probability": round(churn_probability, 4),
        "threshold": threshold,
        "predicted_churn": predicted_churn,
        "prediction": (
            "Likely to Churn"
            if predicted_churn == 1
            else "Not Likely to Churn"
        )
    }
