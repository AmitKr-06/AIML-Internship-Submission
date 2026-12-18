import pandas as pd

from functools import lru_cache
from pathlib import Path
from src.utils import load_object


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def load_uplift_models():
    """
    Load the existing trained uplift model bundles.
    Both bundles are loaded only once and reused.
    """

    x_learner_path = (PROJECT_ROOT / "artifacts" / "x_learner_src.pkl")

    two_model_path = (PROJECT_ROOT / "artifacts" / "two_model_uplift_src.pkl")

    x_learner_bundle = load_object(x_learner_path)
    two_model_bundle = load_object(two_model_path)

    return x_learner_bundle, two_model_bundle


def predict_uplift(customer_data: dict, estimator: str) -> dict:
    """
    Estimate retention uplift for each available offer.

    Positive uplift means the model estimates a higher
    retention probability under the offer than under control.
    """

    # Load existing trained model bundles
    x_learner_bundle, two_model_bundle = load_uplift_models()

    # Select the requested estimator
    if estimator == "x_learner":
        bundle = x_learner_bundle
    elif estimator == "two_model_lr":
        bundle = two_model_bundle
    else:
        raise ValueError(f"Unsupported estimator: {estimator}")

    # Get features and preprocessor from the saved bundle
    features = bundle["features"]
    preprocessor = bundle["preprocessor"]

    # Keep only the features required by the trained models
    input_data = {feature: customer_data[feature] for feature in features}

    # Create DataFrame in the exact training feature order
    input_df = pd.DataFrame([input_data], columns=features)

    # Apply the preprocessor saved with the uplift models
    X_processed = preprocessor.transform(input_df)

    # Store estimated uplift for each offer
    uplift_by_offer = {}

    if estimator == "x_learner":

        offer_models = bundle["multi_offer"]
        for offer_name, model in offer_models.items():
            uplift = float(model.effect(X_processed).ravel()[0])
            uplift_by_offer[offer_name] = round(uplift, 4)
    else:
        offer_models = bundle["multi_offer_lr"]
        for offer_name, models in offer_models.items():
            control_probability = float(models["control"].predict_proba(X_processed)[0, 1])
            treated_probability = float(models["treated"].predict_proba(X_processed)[0, 1])
            uplift = (treated_probability - control_probability)
            uplift_by_offer[offer_name] = round(uplift, 4)

    # Select the offer with the highest positive uplift
    best_offer = max(uplift_by_offer, key=uplift_by_offer.get)
    best_offer_uplift = uplift_by_offer[best_offer]

    if best_offer_uplift <= 0:
        best_offer = "no offer"
        best_offer_uplift = 0.0

    return {
        "customer_id": customer_data.get("customer_id"),
        "estimator": estimator,
        "uplift_by_offer": uplift_by_offer,
        "best_offer": best_offer,
        "best_offer_uplift": best_offer_uplift
    }
