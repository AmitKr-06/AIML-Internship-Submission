"""
Vehicle gate: checks whether the image shows a vehicle (NB11, Cell 23).

Uses the COCO YOLOv8s model and keeps only the four COCO vehicle classes
(car, motorcycle, bus, truck). This gate gives a SIGNAL, not a final decision:
on real damaged photos its recall is only 0.684 (NB11), so policy/gate_policy.py
decides what to do with it.

States (constants.VehicleState):
  absent     no vehicle box at conf >= confidence_threshold
  uncertain  best vehicle box has conf < uncertain_below
  present    best vehicle box has conf >= uncertain_below

The thresholds and the COCO class ids come from the contract (vehicle_gate section).

Run standalone:
    python -m src.vehicle.vehicle_gate
"""
from dataclasses import dataclass
from typing import Optional

from PIL import Image
from ultralytics import YOLO

from src.config import get_config
from src.constants import VehicleState
from src.logger import get_logger

logger = get_logger(__name__)


# What the gate returns for one image.
@dataclass(frozen=True)
class VehicleGateResult:
    state: str                        # "absent" | "uncertain" | "present"
    vehicle_class: Optional[str]      # "car", "truck", ...; None when absent
    confidence: Optional[float]       # best vehicle box confidence; None when absent
    n_detections: int                 # number of vehicle boxes found


# Loads the COCO YOLOv8s from the path in the contract (get_config already checked its hash).
def load_vehicle_model() -> YOLO:
    cfg = get_config().vehicle_gate
    return YOLO(str(cfg.weights_path))


# Turns the best vehicle confidence into a state (same rule as NB11 gate_policy).
def vehicle_state(confidence: Optional[float], uncertain_below: float) -> str:
    if confidence is None:
        return VehicleState.ABSENT
    if confidence < uncertain_below:
        return VehicleState.UNCERTAIN
    return VehicleState.PRESENT


# Runs the COCO detector on one RGB image and returns the gate result.
def check_vehicle(image: Image.Image, model: YOLO) -> VehicleGateResult:
    cfg = get_config().vehicle_gate
    id_to_name = cfg.id_to_name()                      # {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    # classes= keeps only the vehicle ids; conf= is the contract threshold (0.20)
    result = model.predict(image, conf=cfg.confidence_threshold,
                           classes=list(id_to_name), verbose=False)[0]

    if len(result.boxes) == 0:
        return VehicleGateResult(VehicleState.ABSENT, None, None, 0)

    best = max(result.boxes, key=lambda b: float(b.conf))        # highest-confidence vehicle box
    confidence = float(best.conf)
    return VehicleGateResult(
        state=vehicle_state(confidence, cfg.uncertain_below),
        vehicle_class=id_to_name[int(best.cls)],
        confidence=confidence,
        n_detections=len(result.boxes),
    )


# Standalone check
if __name__ == "__main__":
    from pathlib import Path

    import numpy as np

    from src.data_ingestion.image_validator import load_rgb_image

    model = load_vehicle_model()

    # 1. a flat grey image should give "absent"
    grey = Image.fromarray(np.full((480, 640, 3), 128, dtype=np.uint8))
    print("grey image :", check_vehicle(grey, model))

    # 2. three real CarDD test images (all damaged cars; NB11: about 68% are found by this gate)
    folder = Path("data/processed/cardd_yolo/images/test")
    for p in sorted(folder.glob("*.jpg"))[:3]:
        print(f"{p.name:12}:", check_vehicle(load_rgb_image(p), model))