"""
3-class severity model (logistic regression, frozen in NB09): minor / moderate / severe. EXPLORATORY.

Input is the 1 x 24 feature row. Output is the class probabilities, the most likely class, and the
expected multiplier P(minor) x 1.0 + P(moderate) x 1.6 + P(severe) x 2.5 that scales the repair cost.
The expected multiplier is used for cost, not the multiplier of the most likely class (NB09 decision).
NB09 showed this model is weak on severe cases (recall 0.53), so its class is only a hint.

Loaded from a pickle written by NB09, only after get_config() has verified its SHA-256.
The loader repeats the NB10 checks: feature order and class order must equal the contract.

Run standalone:
    python -m src.severity.severity_model
"""
import pickle
from dataclasses import dataclass
from typing import Dict

import numpy as np

from src.config import get_config
from src.exception import ConfigError, ContractViolationError
from src.logger import get_logger
from src.severity.cost_estimator import expected_multiplier

logger = get_logger(__name__)


# What the severity model returns for one image.
@dataclass(frozen=True)
class SeverityResult:
    severity_class: str                # most likely class (exploratory)
    class_probs: Dict[str, float]      # {"minor": ..., "moderate": ..., "severe": ...}
    expected_multiplier: float         # used by the cost estimate


# Loads the logistic-regression model and checks it against the contract.
def load_severity_model():
    cfg = get_config().severity_and_cost
    if cfg is None:
        raise ConfigError("Contract has no severity_and_cost section")
    with open(cfg.severity_weights_path, "rb") as f:
        package = pickle.load(f)
    model = package["model"]

    if package["feature_cols"] != list(cfg.features):
        raise ContractViolationError("Severity model feature order differs from the contract")
    if list(package["classes"]) != list(cfg.class_order):
        raise ContractViolationError("Severity model class order differs from the contract")
    if list(model.classes_) != [0, 1, 2]:
        raise ContractViolationError(f"Severity model classes are {list(model.classes_)}, expected [0, 1, 2]")
    return model


# Probabilities, class and expected multiplier for one 1 x 24 feature row.
def predict_severity(features: np.ndarray, model) -> SeverityResult:
    cfg = get_config().severity_and_cost
    probs = model.predict_proba(features)[0]                  # columns follow model.classes_ = [0, 1, 2] = class_order
    return SeverityResult(
        severity_class=cfg.class_order[int(probs.argmax())],
        class_probs={name: float(p) for name, p in zip(cfg.class_order, probs)},
        expected_multiplier=expected_multiplier(probs, cfg.severity_multipliers),
    )


# Standalone check. Run with: python -m src.severity.severity_model
if __name__ == "__main__":
    from src.severity.features import feature_vector

    model = load_severity_model()
    order = get_config().severity_and_cost.features
    examples = {
        "one small scratch": [{"cls": 1, "conf": 0.6, "x": 0.5, "y": 0.5, "w": 0.10, "h": 0.05}],
        "large shattered glass": [{"cls": 3, "conf": 0.9, "x": 0.5, "y": 0.5, "w": 0.80, "h": 0.70}],
    }
    for name, boxes in examples.items():
        print(f"{name:22}:", predict_severity(feature_vector(boxes, order), model))