"""
Unit tests for features, triage and cost. No models or data files needed.
"""
import pytest

from src.severity.cost_estimator import cost_range, expected_multiplier, merge_boxes, validate_boxes
from src.severity.features import FEATURES, feature_vector, features_from_dets, union_area_pct
from src.severity.triage import TIER_HIGH, TIER_LOW, TIER_REVIEW, models_disagree, triage_tier

COST_TABLE = {"dent": 4500, "scratch": 2500, "crack": 3500, "glass shatter": 8000, "lamp broken": 5000, "tire flat": 3000}
LOW_BELOW = 0.15000000000000002      # the exact frozen threshold (NB09)


def det(cls=0, conf=0.8, x=0.5, y=0.5, w=0.2, h=0.2):
    return {"cls": cls, "conf": conf, "x": x, "y": y, "w": w, "h": h}


def test_feature_list_has_24_unique_names():
    assert len(FEATURES) == 24 and len(set(FEATURES)) == 24


def test_features_keys_match_feature_list():
    assert list(features_from_dets([det()])) == FEATURES


def test_empty_detections_give_zeros():
    assert all(v == 0.0 for v in features_from_dets([]).values())


def test_single_box_values():
    f = features_from_dets([det(cls=0, conf=0.8)])
    assert f["dent_count"] == 1 and f["n_damage"] == 1 and f["n_high_conf"] == 1
    assert f["sum_area_pct"] == pytest.approx(4.0)
    assert f["union_area_pct"] == pytest.approx(4.0, abs=0.2)
    assert f["weighted_damage_score"] == pytest.approx(0.04)
    assert f["has_component"] == 0.0 and f["largest_ratio"] == pytest.approx(1.0)


def test_component_class_features():
    f = features_from_dets([det(cls=3, w=0.5, h=0.5)])
    assert f["glass_count"] == 1 and f["component_count"] == 1 and f["has_component"] == 1.0
    assert f["max_component_area_pct"] == pytest.approx(25.0)


def test_identical_boxes_overlap():
    f = features_from_dets([det(), det()])
    assert f["overlap_ratio"] == pytest.approx(0.5, abs=0.03)
    assert union_area_pct([det(), det()]) == pytest.approx(union_area_pct([det()]))


def test_feature_vector_follows_the_given_order():
    v = feature_vector([det(cls=1)], FEATURES)
    assert v.shape == (1, 24) and v[0, FEATURES.index("scratch_count")] == 1
    reordered = ["scratch_count"] + [n for n in FEATURES if n != "scratch_count"]
    assert feature_vector([det(cls=1)], reordered)[0, 0] == 1


@pytest.mark.parametrize("risk,tier", [(0.0, TIER_LOW), (0.15, TIER_LOW), (0.1500001, TIER_REVIEW),
                                       (0.6999, TIER_REVIEW), (0.7, TIER_HIGH), (1.0, TIER_HIGH)])
def test_triage_boundaries(risk, tier):
    assert triage_tier(risk, LOW_BELOW, 0.7) == tier


def test_models_disagree():
    assert models_disagree(TIER_REVIEW, "minor") is True
    assert models_disagree(TIER_LOW, "minor") is False
    assert models_disagree(TIER_LOW, "moderate") is True
    assert models_disagree(TIER_HIGH, "severe") is False


def test_validate_boxes_drops_and_clips():
    kept, warns = validate_boxes([det(), {"cls": "x"}, det(cls=9), det(conf=1.5), det(w=0.0),
                                  det(x=0.95, w=0.3), det(x=2.0, y=2.0), {**det(), "conf": float("nan")}])
    assert len(kept) == 2
    assert any("malformed" in w for w in warns) and any("clipped" in w for w in warns)
    assert any("outside_image" in w for w in warns)
    assert all(0 <= d["x"] - d["w"] / 2 and d["x"] + d["w"] / 2 <= 1 + 1e-9 for d in kept)


def test_merge_keeps_best_same_class_duplicate_only():
    merged = merge_boxes([det(conf=0.5), det(conf=0.9), det(cls=1, conf=0.6)])
    assert len(merged) == 2 and max(d["conf"] for d in merged if d["cls"] == 0) == 0.9


def test_cost_range_matches_table():
    assert cost_range([det(cls=0)], 1.0, COST_TABLE, 0.2) == {"low": 3600, "high": 5400}
    assert cost_range([det(cls=0), det(cls=3)], 2.0, COST_TABLE, 0.2) == {"low": 20000, "high": 30000}


def test_expected_multiplier():
    assert expected_multiplier([1, 0, 0], [1.0, 1.6, 2.5]) == pytest.approx(1.0)
    assert expected_multiplier([0, 0.5, 0.5], [1.0, 1.6, 2.5]) == pytest.approx(2.05)