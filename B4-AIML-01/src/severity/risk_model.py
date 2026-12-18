"""
Binary risk model (CatBoost, frozen in NB09): how likely is moderate-or-severe damage? (NB10 Cells 5, 6, 14)

Input is the 1 x 24 feature row. Output is a risk score and a triage tier.
The score ranks images for triage. It is NOT a calibrated probability and NOT a fraud probability,
and the low tier ("low_risk_preliminary") is never an approval.

The weights file is a pickle written by NB09. It is loaded only after get_config() has verified its SHA-256,
and only files we created ourselves may be loaded this way. The loader also repeats the NB10 checks:
feature order, threshold and class order must equal the contract.

Run standalone:
    python -m src.severity.risk_model
"""
import pickle
from dataclasses import dataclass

import numpy as np

from src.config import get_config
from src.exception import ConfigError, ContractViolationError
from src.logger import get_logger
from src.severity.triage import triage_tier

logger = get_logger(__name__)


# What the risk model returns for one image.
@dataclass(frozen=True)
class RiskResult:
    risk_score: float        # Uncalibrated model ranking score for moderate-or-severe damage
    tier: str                # "low_risk_preliminary" | "human_review" | "priority_inspection"


# Loads the CatBoost model and checks it against the contract.
def load_risk_model():
    cfg = get_config().severity_and_cost
    if cfg is None:
        raise ConfigError("Contract has no severity_and_cost section")
    with open(cfg.risk_weights_path, "rb") as f:
        package = pickle.load(f)
    model = package["model"]

    if package["feature_cols"] != list(cfg.features):
        raise ContractViolationError("Risk model feature order differs from the contract")
    if abs(package["threshold"] - cfg.low_below) > 1e-9:
        raise ContractViolationError("Risk model threshold differs from the contract")
    if list(model.classes_) != [0, 1]:
        raise ContractViolationError(f"Risk model classes are {list(model.classes_)}, expected [0, 1]")
    return model


# Risk score and tier for one 1 x 24 feature row (class 1 = moderate or severe).
def predict_risk(features: np.ndarray, model) -> RiskResult:
    cfg = get_config().severity_and_cost
    risk = float(model.predict_proba(features)[0, 1])
    return RiskResult(risk, triage_tier(risk, cfg.low_below, cfg.high_at_or_above))


# Standalone check. Run with: python -m src.severity.risk_model
if __name__ == "__main__":
    from src.severity.features import feature_vector

    model = load_risk_model()
    order = get_config().severity_and_cost.features
    examples = {
        "one small scratch": [{"cls": 1, "conf": 0.6, "x": 0.5, "y": 0.5, "w": 0.10, "h": 0.05}],
        "large shattered glass": [{"cls": 3, "conf": 0.9, "x": 0.5, "y": 0.5, "w": 0.80, "h": 0.70}],
    }
    for name, boxes in examples.items():
        print(f"{name:22}:", predict_risk(feature_vector(boxes, order), model))