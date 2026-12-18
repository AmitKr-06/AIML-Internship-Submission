# scripts/update_contract.py
import json, hashlib, shutil
from pathlib import Path

ROOT = Path(".").resolve()
pc_path = ROOT / "configs" / "pipeline_config.json"
contract_path = ROOT / "configs" / "input_gate_contract.json"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

pc = json.load(open(pc_path, encoding="utf-8"))
contract = json.load(open(contract_path, encoding="utf-8"))

assert len(pc["features"]) == 24 and len(set(pc["features"])) == 24
assert abs(pc["triage_cuts"]["low_below"] - pc["binary_threshold"]) < 1e-9
assert abs(pc["yolo_conf_threshold"] - pc["box_conf"]) < 1e-9
for key in ("binary_model", "three_class_model"):
    assert (ROOT / pc[key]).exists(), f"{pc[key]} not found"

shutil.copy(contract_path, contract_path.with_name("input_gate_contract.backup.json"))

contract["severity_and_cost"] = {
    "risk_model": {
        "weights": pc["binary_model"], "sha256": sha256(ROOT / pc["binary_model"]),
        "threshold": pc["binary_threshold"], "class_map": pc["binary_class_map"],
    },
    "severity_model": {
        "weights": pc["three_class_model"], "sha256": sha256(ROOT / pc["three_class_model"]),
        "class_order": pc["class_order"], "class_map": pc["three_class_map"],
    },
    "features": pc["features"],
    "triage_cuts": pc["triage_cuts"],
    "yolo": {"conf": pc["yolo_conf_threshold"],
             "note": "iou and all other settings stay at the Ultralytics defaults, exactly as in NB10"},
    "cost": {
        "currency": pc["currency"], "cost_table_inr": pc["cost_table_inr"],
        "severity_multipliers": pc["severity_multipliers"], "cost_band": pc["cost_band"],
        "aggregation": pc["cost_aggregation"], "status": pc["cost_status"],
    },
    "output_status": pc["output_status"],
    "disclaimer": pc["disclaimer"],
}

contract["policy"].update({
    "MAX_BYTES": 25 * 1024 * 1024,
    "MAX_PIXELS": 60_000_000,
    "ALLOWED_FORMATS": ["JPEG", "MPO", "PNG", "WEBP", "BMP"],
})

with open(contract_path, "w", encoding="utf-8") as f:
    json.dump(contract, f, indent=2, default=str)

print("Contract updated:", len(contract["severity_and_cost"]["features"]), "features")
print("   yolo:", contract["severity_and_cost"]["yolo"])