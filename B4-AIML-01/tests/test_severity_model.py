"""
Tests for the 3-class severity model. The parity test reproduces NB10 Cell 9 on the 3-class numbers NB09 reported:
macro-F1 0.580, quadratic kappa 0.485, recalls 0.941 / 0.524 / 0.525, multiplier MAE 0.326, bias -0.141.
"""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

from src.config import get_config
from src.constants import DATA_DIR, REPORTS_DIR
from src.severity.features import feature_vector
from src.severity.severity_model import load_severity_model, predict_severity

NB09_LABELS = DATA_DIR / "processed" / "severity_dataset" / "test2_labels_consensus.csv"
CACHE_TEST = REPORTS_DIR / "metrics" / "pred_cache_test.json"


@pytest.fixture(scope="module")
def model():
    return load_severity_model()


def test_probabilities_sum_to_one_and_multiplier_is_in_range(model):
    cfg = get_config().severity_and_cost
    box = [{"cls": 3, "conf": 0.9, "x": 0.5, "y": 0.5, "w": 0.8, "h": 0.7}]
    result = predict_severity(feature_vector(box, cfg.features), model)
    assert abs(sum(result.class_probs.values()) - 1.0) < 1e-9
    assert min(cfg.severity_multipliers) <= result.expected_multiplier <= max(cfg.severity_multipliers)
    assert list(result.class_probs) == ["minor", "moderate", "severe"]


@pytest.mark.skipif(not (NB09_LABELS.exists() and CACHE_TEST.exists()), reason="NB09/NB10 reference files not available")
def test_matches_nb09_test2_metrics(model):
    cfg = get_config().severity_and_cost
    order = list(cfg.class_order)
    multipliers = np.array(cfg.severity_multipliers)
    with open(CACHE_TEST) as f:
        cache = {item["image"]: item["pred"] for item in json.load(f)}
    labels = pd.read_csv(NB09_LABELS)
    labels = labels[labels["label"].isin(order)]

    y_true, y_pred, expected = [], [], []
    for _, row in labels.iterrows():
        boxes = [d for d in cache[row["key"].split("/", 1)[1]] if d["conf"] >= cfg.yolo_conf]
        result = predict_severity(feature_vector(boxes, cfg.features), model)
        y_true.append(order.index(row["label"]))
        y_pred.append(order.index(result.severity_class))
        expected.append(result.expected_multiplier)

    y_true, y_pred, expected = np.array(y_true), np.array(y_pred), np.array(expected)
    error = expected - multipliers[y_true]
    assert abs(f1_score(y_true, y_pred, average="macro") - 0.580) < 0.002
    assert abs(cohen_kappa_score(y_true, y_pred, weights="quadratic") - 0.485) < 0.002
    assert np.allclose(recall_score(y_true, y_pred, average=None), [0.941, 0.524, 0.525], atol=0.002)
    assert abs(np.abs(error).mean() - 0.326) < 0.002
    assert abs(error.mean() - (-0.141)) < 0.002