"""
Severity assessment for ONE image from its damage boxes (NB10 Cell 13, assess_from_dets).

Steps: validate boxes -> (no boxes: stop, manual review) -> 24 features -> risk score and triage tier
-> 3-class severity and expected multiplier -> repair cost range (plain and merged) -> warnings.

Everything here is advisory. The risk score is a triage ranking, the severity class is exploratory,
and the cost is illustrative (INR, not validated against repair invoices).
No boxes found does NOT mean the vehicle is undamaged.
"""
from typing import Dict, Sequence

import numpy as np

from src.config import get_config
from src.constants import EXPECTED_DAMAGE_CLASSES
from src.severity.cost_estimator import cost_range, merge_boxes, validate_boxes
from src.severity.features import features_from_dets
from src.severity.risk_model import predict_risk
from src.severity.severity_model import predict_severity
from src.severity.triage import TIER_LOW, models_disagree


# Builds the severity part of the result from the damage boxes (NB10 box format).
def assess_from_dets(dets: Sequence[Dict], risk_model, severity_model) -> Dict:
    cfg = get_config().severity_and_cost
    dets, warnings = validate_boxes(dets)
    # Match NB09: only detections at or above the configured YOLO threshold
    dets = [d for d in dets if d['conf'] >= cfg.yolo_conf]

    # No boxes: the models are not run and no cost is given.
    if not dets:
        return {"detection_status": "no_damage_detected", "risk_assessment": "requires_manual_review",
                "detections": [], "risk_score": None, "triage_tier": None, "severity_class": None,
                "severity_probs": None, "models_disagree": None, "expected_multiplier": None,
                "cost_estimate": None, "cost_status": "not_available",
                "warnings": warnings + ["no_damage_detected_does_not_confirm_vehicle_is_undamaged"]}

    f = features_from_dets(dets)
    x = np.array([[f[name] for name in cfg.features]])          # one row, in the order the models were trained on
    risk = predict_risk(x, risk_model)
    severity = predict_severity(x, severity_model)
    disagree = models_disagree(risk.tier, severity.severity_class)

    plain = cost_range(dets, severity.expected_multiplier, cfg.cost_table_inr, cfg.cost_band)
    merged_dets = merge_boxes(dets)
    merged = cost_range(merged_dets, severity.expected_multiplier, cfg.cost_table_inr, cfg.cost_band)

    warnings = list(warnings) + ["severity_class_is_exploratory", "cost_is_illustrative"]
    if disagree:
        warnings.append("models_disagree")
    if risk.tier == TIER_LOW:
        warnings.append("low_risk_is_not_an_approval")
    if len(merged_dets) < len(dets):
        warnings.append("duplicate_boxes_found_estimate_differs_when_merged")
    if max(f["dent_count"], f["scratch_count"], f["crack_count"]) >= 3:
        warnings.append("repeated_same_type_boxes_cost_may_be_overstated")

    return {
        "detection_status": "damage_detected", "risk_assessment": risk.tier,
        "detections": [{"class": EXPECTED_DAMAGE_CLASSES[d["cls"]], "confidence": round(d["conf"], 3),
                        "bbox": [round(d["x"] - d["w"] / 2, 4), round(d["y"] - d["h"] / 2, 4),
                                 round(d["w"], 4), round(d["h"], 4)]} for d in dets],
        "risk_score": round(risk.risk_score, 4), "triage_tier": risk.tier,
        "severity_class": severity.severity_class,
        "severity_probs": {k: round(v, 4) for k, v in severity.class_probs.items()},
        "models_disagree": bool(disagree), "expected_multiplier": round(severity.expected_multiplier, 3),
        "cost_estimate": {"plain": plain, "merged": merged, "primary": "plain", "currency": cfg.currency},
        "cost_status": "illustrative", "warnings": warnings,
    }