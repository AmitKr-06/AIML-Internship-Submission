"""
Bounding-box validation, same-class merging, and illustrative repair
cost estimation in INR.

Based on NB10 Cells 11-13.

IMPORTANT:
- Cost prices, severity multipliers, and uncertainty bands are
  illustrative assumptions, not invoice-validated values.
- The caller supplies the cost table and uncertainty band.
- The plain estimate counts every valid detection.
- The merged estimate removes overlapping same-class duplicates.
- Neither estimate represents a confirmed repair quotation.
"""
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Dict, List, Tuple
import numpy as np

from src.constants import EXPECTED_DAMAGE_CLASSES


# Same-class boxes with IoU above this threshold are considered
# duplicates in the merged estimate.
MERGE_IOU = 0.7
_EPSILON = 1e-6

def _is_finite_number(value) -> bool:
    """Return True only for finite real numeric values, excluding bool."""
    if isinstance(value, (bool, np.bool_)):
        return False

    if not isinstance(value, Real):
        return False

    try:
        return bool(np.isfinite(value))
    except (TypeError, ValueError):
        return False

def _valid_class_id(value) -> bool:
    """
    Check that a class ID is an integer and belongs to the
    frozen damage-class mapping.

    Integer-valued numeric representations are accepted.
    Fractional values and booleans are rejected.
    """
    if isinstance(value, (bool, np.bool_)):
        return False

    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return False

    return (np.isfinite(numeric) and numeric.is_integer()
        and 0 <= numeric < len(EXPECTED_DAMAGE_CLASSES))

def validate_boxes(dets: Sequence[Dict]) -> Tuple[List[Dict], List[str]]:
    """
    Validate normalized center-based YOLO detections.

    Expected input:
        {
            "cls": integer class ID,
            "conf": confidence,
            "x": normalized center x,
            "y": normalized center y,
            "w": normalized width,
            "h": normalized height
        }

    Partially out-of-bounds boxes are clipped.
    Boxes entirely outside the image are dropped.

    Returns:
        (valid_boxes, warnings)
    """
    kept: List[Dict] = []
    warns: List[str] = []

    if not isinstance(dets, Sequence) or isinstance(dets, (str, bytes, bytearray)):
        return [], ["detections_invalid_container"]

    for i, detection in enumerate(dets):
        if not isinstance(detection, Mapping):
            warns.append(f"box_{i}_malformed_dropped")
            continue

        try:
            required_keys = ("cls", "conf", "x", "y", "w", "h")
            if any(key not in detection for key in required_keys):
                raise KeyError("Missing detection field")
            raw_class = detection["cls"]

            if not _valid_class_id(raw_class):
                warns.append(f"box_{i}_invalid_values_dropped")
                continue
            values = [float(detection[key]) for key in ("conf", "x", "y", "w", "h")]
        except (KeyError, TypeError, ValueError, OverflowError):
            warns.append(f"box_{i}_malformed_dropped")
            continue

        if not np.all(np.isfinite(values)):
            warns.append(f"box_{i}_invalid_values_dropped")
            continue
        conf, x, y, w, h = values
        class_id = int(float(raw_class))

        if not (0.0 <= conf <= 1.0):
            warns.append(f"box_{i}_invalid_values_dropped")
            continue
        if w <= 0.0 or h <= 0.0:
            warns.append(f"box_{i}_zero_size_dropped")
            continue
        # Convert center-based coordinates to corner coordinates.
        x1 = x - w / 2.0
        y1 = y - h / 2.0
        x2 = x + w / 2.0
        y2 = y + h / 2.0
        # Clip coordinates to the normalized image boundary.
        cx1 = max(0.0, x1)
        cy1 = max(0.0, y1)
        cx2 = min(1.0, x2)
        cy2 = min(1.0, y2)

        if (x1 < -_EPSILON or y1 < -_EPSILON or x2 > 1.0 + _EPSILON or y2 > 1.0 + _EPSILON):
            warns.append(f"box_{i}_out_of_bounds_clipped")
        clipped_w = cx2 - cx1
        clipped_h = cy2 - cy1

        if clipped_w <= _EPSILON or clipped_h <= _EPSILON:
            warns.append(f"box_{i}_outside_image_dropped")
            continue

        kept.append(
            {"cls": class_id, "conf": conf,
                "x": (cx1 + cx2) / 2.0,
                "y": (cy1 + cy2) / 2.0,
                "w": clipped_w,
                "h": clipped_h,
            }
        )
    return kept, warns

def box_iou(a: Dict, b: Dict) -> float:
    """
    Calculate IoU for two normalized center-based boxes.

    Inputs are expected to be validated detections.
    """
    x1 = max(a["x"] - a["w"] / 2.0, b["x"] - b["w"] / 2.0)
    y1 = max(a["y"] - a["h"] / 2.0, b["y"] - b["h"] / 2.0)

    x2 = min(a["x"] + a["w"] / 2.0, b["x"] + b["w"] / 2.0)
    y2 = min(a["y"] + a["h"] / 2.0, b["y"] + b["h"] / 2.0)

    intersection = (max(0.0, x2 - x1) * max(0.0, y2 - y1))
    area_a = a["w"] * a["h"]
    area_b = b["w"] * b["h"]

    union = area_a + area_b - intersection

    return intersection / union if union > 0.0 else 0.0

def merge_boxes(dets: Sequence[Dict], thr: float = MERGE_IOU) -> List[Dict]:
    """
    Remove overlapping same-class duplicate detections.

    Retains the highest-confidence detection first.
    Different damage classes are never merged.
    """
    if not _is_finite_number(thr) or not (0.0 <= thr <= 1.0):
        raise ValueError("IoU threshold must be finite and between 0 and 1.")

    if not isinstance(dets, Sequence) or isinstance(dets, (str, bytes, bytearray)):
        raise TypeError("Detections must be a sequence of validated boxes.")

    kept: List[Dict] = []

    for detection in dets:
        if not isinstance(detection, Mapping):
            raise ValueError("merge_boxes received a malformed detection.")

        required = ("cls", "conf", "x", "y", "w", "h")

        if any(key not in detection for key in required):
            raise ValueError("merge_boxes received a detection with missing fields.")

        if (not _valid_class_id(detection["cls"])
            or not all(_is_finite_number(detection[key])
                for key in ("conf", "x", "y", "w", "h"))
            or not (0.0 <= float(detection["conf"]) <= 1.0)
            or float(detection["w"]) <= 0.0 or float(detection["h"]) <= 0.0):
            raise ValueError("merge_boxes received an invalid detection.")

    for detection in sorted(dets, key=lambda item: -float(item["conf"])):
        duplicate = any(
            existing["cls"] == detection["cls"]
            and box_iou(existing, detection) > thr for existing in kept)

        if not duplicate:
            kept.append(dict(detection))
    return kept


def cost_range(dets: Sequence[Dict], multiplier: float, cost_table: Dict[str, float], band: float) -> Dict[str, int]:
    """
    Calculate an illustrative INR repair-cost range.

    Formula:
        base = sum(unit_price_per_detection) * severity_multiplier

        low  = round(base * (1 - band))
        high = round(base * (1 + band))

    The estimate is not an invoice or an approved claim amount.
    """
    if not _is_finite_number(multiplier) or multiplier < 0:
        raise ValueError("Cost multiplier must be finite and non-negative.")

    if not _is_finite_number(band) or not (0.0 <= band < 1.0):
        raise ValueError("Cost uncertainty band must be in [0, 1).")

    if not isinstance(cost_table, Mapping):
        raise TypeError("Cost table must be a mapping of class names to prices.")

    for class_name, price in cost_table.items():
        if not _is_finite_number(price) or price < 0:
            raise ValueError(f"Invalid unit price configured for class: {class_name}")

    if not isinstance(dets, Sequence) or isinstance(dets, (str, bytes, bytearray)):
        raise TypeError("Detections must be a sequence of validated boxes.")

    base_unit_cost = 0.0

    for detection in dets:
        if not isinstance(detection, Mapping):
            raise ValueError("Cost estimation received a malformed detection.")

        if "cls" not in detection or not _valid_class_id(detection["cls"]):
            raise ValueError("Cost estimation received an invalid class ID.")

        class_id = int(float(detection["cls"]))
        class_name = EXPECTED_DAMAGE_CLASSES[class_id]

        if class_name not in cost_table:
            raise ValueError(f"Missing cost-table entry for damage class: {class_name}")

        base_unit_cost += float(cost_table[class_name])

    base = base_unit_cost * float(multiplier)

    return {
        "low": int(round(base * (1.0 - float(band)))),
        "high": int(round(base * (1.0 + float(band)))),
    }


def expected_multiplier(class_probs: Sequence[float], multipliers: Sequence[float]) -> float:
    """
    Calculate expected severity multiplier:

        P(minor)    * minor_multiplier
        + P(moderate) * moderate_multiplier
        + P(severe) * severe_multiplier

    This is probability-weighted expectation, not argmax severity.
    """
    try:
        probabilities = np.asarray(class_probs, dtype=float)
        severity_multipliers = np.asarray(multipliers, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Probabilities and multipliers must be numeric sequences.") from exc

    if probabilities.ndim != 1 or severity_multipliers.ndim != 1:
        raise ValueError("Probabilities and multipliers must be one-dimensional.")

    if probabilities.size == 0 or probabilities.size != severity_multipliers.size:
        raise ValueError("Probabilities and multipliers must have the same non-zero length.")

    if (not np.all(np.isfinite(probabilities)) or not np.all(np.isfinite(severity_multipliers))):
        raise ValueError("Probabilities and multipliers must be finite.")

    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("Class probabilities must be between 0 and 1.")

    if np.any(severity_multipliers < 0.0):
        raise ValueError("Severity multipliers cannot be negative.")

    return float(np.dot(probabilities, severity_multipliers))
