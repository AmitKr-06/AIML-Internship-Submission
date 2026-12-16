import pytest
from src.severity.cost_estimator import (validate_boxes, merge_boxes, cost_range, expected_multiplier)

def valid_box(**overrides):
    box = {
        "cls": 0, "conf": 0.9,
        "x": 0.5, "y": 0.5,
        "w": 0.2, "h": 0.2,
    }
    box.update(overrides)
    return box

def test_fractional_class_id_is_rejected():
    boxes, warnings = validate_boxes([valid_box(cls=1.5)])

    assert boxes == []
    assert "box_0_invalid_values_dropped" in warnings


def test_boolean_class_id_is_rejected():
    boxes, warnings = validate_boxes([valid_box(cls=True)])

    assert boxes == []
    assert "box_0_invalid_values_dropped" in warnings


def test_integer_valued_class_id_is_accepted():
    boxes, warnings = validate_boxes([valid_box(cls=1.0)])

    assert len(boxes) == 1
    assert boxes[0]["cls"] == 1
    assert warnings == []


def test_malformed_detection_is_dropped():
    boxes, warnings = validate_boxes([{"cls": 0, "conf": 0.9}])

    assert boxes == []
    assert "box_0_malformed_dropped" in warnings


def test_non_mapping_detection_is_dropped():
    boxes, warnings = validate_boxes(["invalid detection"])

    assert boxes == []
    assert "box_0_malformed_dropped" in warnings


def test_invalid_detection_container_is_handled():
    boxes, warnings = validate_boxes(None)

    assert boxes == []
    assert warnings == ["detections_invalid_container"]


def test_out_of_bounds_box_is_clipped():
    boxes, warnings = validate_boxes([valid_box(x=0.95, w=0.4)])

    assert len(boxes) == 1
    assert boxes[0]["x"] <= 1.0
    assert boxes[0]["x"] + boxes[0]["w"] / 2 <= 1.0
    assert "box_0_out_of_bounds_clipped" in warnings


def test_box_entirely_outside_image_is_dropped():
    boxes, warnings = validate_boxes([valid_box(x=1.5)])

    assert boxes == []
    assert "box_0_outside_image_dropped" in warnings


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_merge_rejects_invalid_iou_threshold(threshold):
    with pytest.raises(ValueError):
        merge_boxes([], thr=threshold)


def test_merge_preserves_different_classes():
    boxes = [valid_box(cls=0, conf=0.95), valid_box(cls=1, conf=0.90)]

    merged = merge_boxes(boxes)

    assert len(merged) == 2


def test_merge_keeps_highest_confidence_duplicate():
    boxes = [valid_box(cls=0, conf=0.80), valid_box(cls=0, conf=0.95)]

    merged = merge_boxes(boxes)

    assert len(merged) == 1
    assert merged[0]["conf"] == 0.95


def test_cost_range_rejects_negative_multiplier():
    with pytest.raises(ValueError):
        cost_range([], -1.0, {}, 0.2)


def test_cost_range_rejects_invalid_band():
    with pytest.raises(ValueError):
        cost_range([], 1.0, {}, 1.0)


def test_cost_range_rejects_missing_class_price():
    with pytest.raises(ValueError):
        cost_range([{"cls": 0}], 1.0, {}, 0.2)


def test_cost_range_empty_detections_returns_zero():
    result = cost_range([], 1.0, {"dent": 1000}, 0.2)

    assert result == {"low": 0, "high": 0}


def test_expected_multiplier_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        expected_multiplier([0.5, 0.5], [1.0, 1.6, 2.5])


def test_expected_multiplier_rejects_nan():
    with pytest.raises(ValueError):
        expected_multiplier([0.5, float("nan"), 0.5], [1.0, 1.6, 2.5])


def test_expected_multiplier_rejects_negative_probabilities():
    with pytest.raises(ValueError):
        expected_multiplier([-0.1, 0.5, 0.6], [1.0, 1.6, 2.5])


def test_expected_multiplier_preserves_weighted_calculation():
    result = expected_multiplier([0.2, 0.3, 0.5], [1.0, 1.6, 2.5])
    assert result == pytest.approx(1.93)
