"""
End-to-end replay of NB11: the full pipeline runs on a random sample of the images NB11 evaluated, and the
signals and outcome are compared with NB11's saved results
(reports/metrics/input_gate/integrated_gate_predictions.csv).
Small differences are possible (image decoding, EXIF rotation, GPU rounding), so up to 5% of the sample may differ.
Every difference is printed.
"""
from pathlib import Path

import pandas as pd
import pytest

from src.constants import PROJECT_ROOT, REPORTS_DIR
from src.pipeline import ClaimPipeline

NB11_DECISIONS = REPORTS_DIR / "metrics" / "input_gate" / "integrated_gate_predictions.csv"
SAMPLE = 60


@pytest.fixture(scope="module")
def pipeline():
    return ClaimPipeline()


# The notebook saved paths relative to notebooks/ (for example ..\data\raw\...); make them absolute.
def _resolve(raw) -> Path:
    p = Path(str(raw).replace("\\", "/"))
    if p.is_absolute() and p.exists():
        return p
    return PROJECT_ROOT.joinpath(*[part for part in p.parts if part != ".."])


@pytest.mark.skipif(not NB11_DECISIONS.exists(), reason="NB11 results not available")
def test_replay_matches_nb11(pipeline):
    sample = pd.read_csv(NB11_DECISIONS).sample(SAMPLE, random_state=0)
    compared, different = 0, []
    for _, row in sample.iterrows():
        path = _resolve(row["path"])
        if not path.exists():
            continue
        compared += 1
        gate = pipeline.assess(path)["gate"]

        if gate["outcome"] != row["outcome"]:
            different.append((path.name, "outcome", row["outcome"], gate["outcome"]))
        elif gate["vehicle"] is not None:                    # image was valid, so the signals exist
            if gate["vehicle"]["state"] != row["vehicle_state"]:
                different.append((path.name, "vehicle_state", row["vehicle_state"], gate["vehicle"]["state"]))
            if gate["yolo_gate_boxes"] != row["n_boxes"]:
                different.append((path.name, "yolo_boxes", row["n_boxes"], gate["yolo_gate_boxes"]))
            if abs(gate["damage_classifier"]["prob_damaged"] - row["dc_prob"]) > 1e-3:
                different.append((path.name, "dc_prob", row["dc_prob"], gate["damage_classifier"]["prob_damaged"]))

    assert compared >= SAMPLE * 0.8, f"only {compared} of {SAMPLE} images found on disk"
    assert len(different) <= SAMPLE * 0.05, f"{len(different)} differences, first: {different[:5]}"