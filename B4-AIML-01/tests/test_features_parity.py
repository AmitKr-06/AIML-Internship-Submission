"""
Parity test: the 24 features must reproduce NB09's saved features (features_v3_all.csv, 270 images).
The boxes come from NB10's cache (pred_cache_val.json / pred_cache_test.json), filtered at the severity
confidence, exactly like NB10 Cell 8 (NB10 result: largest difference 1.42e-14).
"""
import json

import pandas as pd
import pytest

from src.config import get_config
from src.constants import DATA_DIR, REPORTS_DIR
from src.severity.features import FEATURES, features_from_dets

NB09_FEATURES = DATA_DIR / "processed" / "severity_dataset" / "features_v3_all.csv"


# The code's feature list and the contract's feature list must be the same list in the same order.
def test_feature_names_match_the_contract():
    assert FEATURES == list(get_config().severity_and_cost.features)


@pytest.mark.skipif(not NB09_FEATURES.exists(), reason="NB09 features not available")
def test_features_match_nb09():
    min_conf = get_config().severity_and_cost.yolo_conf
    caches = {}
    for split in ("val", "test"):
        path = REPORTS_DIR / "metrics" / f"pred_cache_{split}.json"
        if not path.exists():
            pytest.skip(f"{path.name} not available")
        with open(path) as f:
            caches[split] = {item["image"]: item["pred"] for item in json.load(f)}

    saved = pd.read_csv(NB09_FEATURES).set_index("key")
    worst = 0.0
    for key, row in saved.iterrows():
        split, image = key.split("/", 1)
        live = features_from_dets([d for d in caches[split][image] if d["conf"] >= min_conf])
        worst = max(worst, max(abs(live[name] - float(row[name])) for name in FEATURES))
    assert worst < 1e-9, f"largest difference {worst:.2e} over {len(saved)} images"