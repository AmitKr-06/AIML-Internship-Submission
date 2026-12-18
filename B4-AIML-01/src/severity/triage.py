"""
Triage tier from the binary risk score (NB09 / NB10 Cell 14).

  risk <  low_below         -> low_risk_preliminary   (preliminary only, NOT an approval)
  risk >= high_at_or_above  -> priority_inspection
  otherwise                 -> human_review

The two cut points come from the contract (severity_and_cost.triage_cuts: 0.15 and 0.70).
The risk score is a ranking score for triage, not a calibrated probability.
"""

TIER_LOW = "low_risk_preliminary"
TIER_REVIEW = "human_review"
TIER_HIGH = "priority_inspection"


# Tier for one risk score. Same comparison order as NB10: first "below low", then "at or above high".
def triage_tier(risk: float, low_below: float, high_at_or_above: float) -> str:
    if risk < low_below:
        return TIER_LOW
    if risk >= high_at_or_above:
        return TIER_HIGH
    return TIER_REVIEW


# True when the two models point in different directions: "low risk" tier but severity not minor, or the reverse.
def models_disagree(tier: str, severity_class: str) -> bool:
    return (tier == TIER_LOW) != (severity_class == "minor")