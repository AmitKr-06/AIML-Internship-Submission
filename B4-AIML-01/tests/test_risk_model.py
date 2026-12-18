"""
Tests for the risk model. The parity test reproduces NB10 Cell 9: the 120 saved test2 probabilities
(reports/metrics/severity/test2_predictions.csv). NB10 result: largest difference 1.11e-16, same flag on 100%.
"""
import json, pytest
import pandas as pd

from src.config import get_config
from src.constants import REPORTS_DIR
from src.severity.features import feature_vector
from src.severity.risk_model import load_risk_model, predict_risk
from src.severity.triage import TIER_LOW

NB09_TEST2 = REPORTS_DIR / "metrics" / "severity" / "test2_predictions.csv"
CACHE_TEST = REPORTS_DIR / "metrics" / "pred_cache_test.json"


@pytest.fixture(scope="module")
def model():
    return load_risk_model()


def test_score_is_between_zero_and_one(model):
    order = get_config().severity_and_cost.features
    box = [{"cls": 1, "conf": 0.6, "x": 0.5, "y": 0.5, "w": 0.1, "h": 0.05}]
    assert 0.0 <= predict_risk(feature_vector(box, order), model).risk_score <= 1.0


@pytest.mark.skipif(not (NB09_TEST2.exists() and CACHE_TEST.exists()), reason="NB09/NB10 reference files not available")
def test_matches_nb09_test2_probabilities(model):
    cfg = get_config().severity_and_cost
    with open(CACHE_TEST) as f:
        cache = {item["image"]: item["pred"] for item in json.load(f)}
    test2 = pd.read_csv(NB09_TEST2)

    worst, same_flag = 0.0, 0
    for _, row in test2.iterrows():
        boxes = [d for d in cache[row["key"].split("/", 1)[1]] if d["conf"] >= cfg.yolo_conf]
        result = predict_risk(feature_vector(boxes, cfg.features), model)
        worst = max(worst, abs(result.risk_score - row["prob"]))
        same_flag += (result.tier != TIER_LOW) == (row["pred"] == 1)      # flagged = at or above the 0.15 threshold
    assert worst < 1e-6, f"largest probability difference {worst:.2e}"
    assert same_flag == len(test2)