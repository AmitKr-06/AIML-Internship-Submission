"""
The 24 YOLO-only severity features (frozen in NB09, reproduced in NB10 Cell 7 and Cell 8).

Input is a list of boxes in the NB10 format (normalised, centre-based):
    {"cls": 0-5, "conf": float, "x": cx, "y": cy, "w": w, "h": h}

The feature NAMES and DEFINITIONS are part of the trained models. The order the models expect is
stored in the contract (severity_and_cost.features), and the loaders check the pickles against it.
tests/test_features_parity.py checks that FEATURES below equals the contract and that every value
reproduces NB09's features_v3_all.csv.

Zero boxes give all-zero features, but such images must never be scored (no damage found is not "undamaged").
"""
from typing import Dict, List, Sequence

import numpy as np

# The 24 feature names (NB09). Do not reorder or rename.
FEATURES: List[str] = [
    "dent_count", "scratch_count", "crack_count", "glass_count", "lamp_count", "tire_count",
    "n_damage", "n_classes", "n_high_conf", "component_count", "has_component",
    "min_conf", "max_conf", "mean_conf", "total_conf",
    "sum_area_pct", "union_area_pct", "largest_area_pct", "mean_area_pct", "std_area_pct",
    "largest_ratio", "overlap_ratio", "max_component_area_pct", "weighted_damage_score",
]

# Part of the feature definitions (NB10 Cell 7), not tunable thresholds.
CLASS_W = {0: 1.0, 1: 0.8, 2: 1.2, 3: 3.0, 4: 2.0, 5: 1.5}   # dent, scratch, crack, glass, lamp, tire
COMPONENT_CLS = (3, 4, 5)                                      # glass shatter, lamp broken, tire flat
HIGH_CONF = 0.7                                                # n_high_conf counts boxes at or above this


# Percent of the image covered by the union of all boxes, on a 200 x 200 grid.
def union_area_pct(dets: Sequence[Dict], grid: int = 200) -> float:
    m = np.zeros((grid, grid), dtype=bool)
    for p in dets:
        x1 = int(np.floor(max(0.0, p["x"] - p["w"] / 2) * grid))
        x2 = int(np.ceil(min(1.0, p["x"] + p["w"] / 2) * grid))
        y1 = int(np.floor(max(0.0, p["y"] - p["h"] / 2) * grid))
        y2 = int(np.ceil(min(1.0, p["y"] + p["h"] / 2) * grid))
        m[y1:y2, x1:x2] = True
    return float(m.mean() * 100)


# All 24 features for one image, as a dict.
def features_from_dets(dets: Sequence[Dict]) -> Dict[str, float]:
    f = {c: 0.0 for c in FEATURES}
    if not dets:
        return f
    cls = [p["cls"] for p in dets]
    conf = [p["conf"] for p in dets]
    area = [p["w"] * p["h"] * 100 for p in dets]
    s = sum(area)
    u = union_area_pct(dets)
    comp_areas = [a for a, c in zip(area, cls) if c in COMPONENT_CLS]
    f.update({
        "dent_count": cls.count(0), "scratch_count": cls.count(1), "crack_count": cls.count(2),
        "glass_count": cls.count(3), "lamp_count": cls.count(4), "tire_count": cls.count(5),
        "n_damage": len(dets), "n_classes": len(set(cls)), "n_high_conf": sum(c >= HIGH_CONF for c in conf),
        "component_count": sum(c in COMPONENT_CLS for c in cls),
        "has_component": float(any(c in COMPONENT_CLS for c in cls)),
        "min_conf": min(conf), "max_conf": max(conf), "mean_conf": float(np.mean(conf)), "total_conf": float(sum(conf)),
        "sum_area_pct": min(s, 100.0), "union_area_pct": u,
        "largest_area_pct": max(area), "mean_area_pct": float(np.mean(area)), "std_area_pct": float(np.std(area)),
        "largest_ratio": max(area) / s if s > 0 else 0.0,
        "overlap_ratio": float(np.clip(1 - u / s, 0, 1)) if s > 0 else 0.0,
        "max_component_area_pct": max(comp_areas) if comp_areas else 0.0,
        "weighted_damage_score": float(sum(CLASS_W[c] * a / 100 for c, a in zip(cls, area))),
    })
    return f


# One row (1 x 24) in the order the models were trained on (pass the contract's feature list).
def feature_vector(dets: Sequence[Dict], feature_order: Sequence[str]) -> np.ndarray:
    f = features_from_dets(dets)
    return np.array([[f[name] for name in feature_order]], dtype=float)