"""
Tests for the damage classifier.
The state rule needs no model. The parity test compares with the scores saved by NB11
(reports/metrics/input_gate/damage_classifier_predictions.csv), the same check NB11 Cell 21c used.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.classification.damage_classifier import check_damage, damage_state, load_damage_classifier
from src.constants import PROJECT_ROOT, ClassifierState
from src.data_ingestion.image_validator import load_rgb_image
from src.preprocessing.transforms import build_classifier_transform

NB11_SCORES = PROJECT_ROOT / "reports" / "metrics" / "input_gate" / "damage_classifier_predictions.csv"


@pytest.fixture(scope="module")
def model():
    return load_damage_classifier(torch.device("cpu"))


# The notebook saved paths relative to notebooks/ (for example ..\data\raw\...); make them absolute.
def _resolve(raw) -> Path:
    p = Path(str(raw).replace("\\", "/"))
    if p.is_absolute() and p.exists():
        return p
    return PROJECT_ROOT.joinpath(*[part for part in p.parts if part != ".."])


@pytest.mark.parametrize("prob,expected", [
    (0.00, ClassifierState.WHOLE),
    (0.19, ClassifierState.WHOLE),
    (0.20, ClassifierState.UNCERTAIN),
    (0.50, ClassifierState.UNCERTAIN),
    (0.80, ClassifierState.UNCERTAIN),
    (0.81, ClassifierState.DAMAGED),
    (1.00, ClassifierState.DAMAGED),
])
def test_state_rule(prob, expected):
    assert damage_state(prob, 0.20, 0.80) == expected


def test_model_is_in_eval_mode(model):
    assert model.training is False


def test_grey_image_gives_valid_probability(model):
    grey = Image.fromarray(np.full((480, 640, 3), 128, dtype=np.uint8))
    r = check_damage(grey, model, build_classifier_transform())
    assert 0.0 <= r.prob_damaged <= 1.0
    assert r.state in (ClassifierState.DAMAGED, ClassifierState.WHOLE, ClassifierState.UNCERTAIN)


@pytest.mark.skipif(not NB11_SCORES.exists(), reason="NB11 scores not available")
def test_matches_nb11_saved_scores(model):
    df = pd.read_csv(NB11_SCORES).sample(20, random_state=0)       # same sample as NB11 Cell 21c
    transform = build_classifier_transform()
    for _, row in df.iterrows():
        path = _resolve(row["path"])
        if not path.exists():
            pytest.skip(f"image not available: {path}")
        r = check_damage(load_rgb_image(path), model, transform)
        assert abs(r.prob_damaged - row["prob_full"]) < 1e-3, (path.name, r.prob_damaged, row["prob_full"])