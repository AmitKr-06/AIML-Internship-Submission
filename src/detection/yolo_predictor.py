"""
Damage YOLO predictor for the CarDD-trained YOLOv8s model.

Two frozen inference profiles:
    Gate:     confidence 0.25, IoU 0.45
    Severity: confidence 0.30, Ultralytics default IoU

Output format is frozen for NB09/NB10 feature parity:
{
    "cls": int,
    "conf": float,
    "x": normalized center x,
    "y": normalized center y,
    "w": normalized width,
    "h": normalized height,
}

Coordinates are normalized to the original image dimensions.
"""
import math
from typing import Dict, List, Optional

from PIL import Image
from ultralytics import YOLO

from src.config import get_config
from src.constants import EXPECTED_DAMAGE_CLASSES
from src.exception import ConfigError, InferenceError, ModelLoadError
from src.logger import get_logger

logger = get_logger(__name__)

def _to_python(value):
    """Convert NumPy/PyTorch scalar or array values into Python values."""
    if hasattr(value, "tolist"):
        value = value.tolist()

    return value


def _single_value(value, field_name: str):
    """Extract exactly one scalar value."""
    value = _to_python(value)

    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise InferenceError(f"YOLO returned an invalid {field_name} value.")
        value = value[0]

    return value


def load_damage_model() -> YOLO:
    """Load the checksum-verified damage detection model."""
    try:
        cfg = get_config().damage_yolo
        model = YOLO(str(cfg.weights_path))
        logger.info("Damage YOLO model loaded successfully.")
        return model
    except Exception as exc:
        raise ModelLoadError(f"Could not load damage YOLO model: {exc}") from exc

def detect_damage(image: Image.Image, model: YOLO, conf: float, iou: Optional[float] = None) -> List[Dict]:
    """
    Detect damage and return normalized center-format boxes.

    When iou=None, the IoU argument is deliberately omitted from predict().
    This preserves the original NB10 severity inference behavior.
    """
    # 1. Validate image
    if not isinstance(image, Image.Image):
        raise InferenceError("YOLO input must be a PIL Image.")

    width, height = image.size

    if width <= 0 or height <= 0:
        raise InferenceError("YOLO input image has invalid dimensions.")

    # 2. Validate inference parameters
    try:
        conf = float(conf)
    except (TypeError, ValueError) as exc:
        raise InferenceError("YOLO confidence must be numeric.") from exc

    if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
        raise InferenceError(f"Invalid YOLO confidence threshold: {conf}")

    if iou is not None:
        try:
            iou = float(iou)
        except (TypeError, ValueError) as exc:
            raise InferenceError("YOLO IoU must be numeric.") from exc

        if not math.isfinite(iou) or not 0.0 <= iou <= 1.0:
            raise InferenceError(f"Invalid YOLO IoU threshold: {iou}")

    if model is None or not callable(getattr(model, "predict", None)):
        raise InferenceError("Invalid YOLO model: predict() is unavailable.")

    # 3. Run inference using the exact requested profile
    settings = {"conf": conf, "verbose": False}

    if iou is not None:
        settings["iou"] = iou

    try:
        results = model.predict(image, **settings)
    except Exception as exc:
        raise InferenceError(f"Damage YOLO inference failed: {exc}") from exc

    if not isinstance(results, (list, tuple)) or len(results) == 0:
        raise InferenceError("Damage YOLO returned no result objects.")

    result = results[0]
    raw_boxes = getattr(result, "boxes", None)

    # An empty detection result is valid.
    if raw_boxes is None:
        return []

    boxes = []

    # 4. Validate and convert detections
    try:
        for index, box in enumerate(raw_boxes):

            cls_raw = _single_value(box.cls, "class")
            conf_raw = _single_value(box.conf, "confidence")

            cls_float = float(cls_raw)
            confidence = float(conf_raw)

            if not math.isfinite(cls_float):
                raise InferenceError(f"Detection {index}: non-finite class ID.")

            if not cls_float.is_integer():
                raise InferenceError(f"Detection {index}: class ID is not an integer.")

            cls = int(cls_float)

            if not 0 <= cls < len(EXPECTED_DAMAGE_CLASSES):
                raise InferenceError(f"Detection {index}: invalid damage class ID {cls}.")

            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise InferenceError(f"Detection {index}: invalid confidence.")

            coordinates = _to_python(box.xyxy)

            if (isinstance(coordinates, (list, tuple))
                and len(coordinates) == 1 and isinstance(coordinates[0], (list, tuple))):
                coordinates = coordinates[0]

            if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 4:
                raise InferenceError(f"Detection {index}: expected four xyxy coordinates.")

            x1, y1, x2, y2 = map(float, coordinates)

            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                raise InferenceError(f"Detection {index}: non-finite coordinates.")

            if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
                raise InferenceError(f"Detection {index}: coordinates outside image bounds "
                    f"or invalid box dimensions.")

            # Preserve NB10 normalized center-coordinate representation.
            boxes.append({"cls": cls,"conf": confidence,
                "x": ((x1 + x2) / 2.0) / width,
                "y": ((y1 + y2) / 2.0) / height,
                "w": (x2 - x1) / width,
                "h": (y2 - y1) / height
            })

    except InferenceError:
        raise
    except Exception as exc:
        raise InferenceError(f"Could not process YOLO detections: {exc}") from exc

    return boxes


def detect_for_gate(image: Image.Image, model: YOLO) -> List[Dict]:
    """Run the frozen NB11 input-gate detection profile."""
    cfg = get_config().damage_yolo

    return detect_damage(image=image, model=model, conf=cfg.conf, iou=cfg.iou)


def detect_for_severity(image: Image.Image, model: YOLO) -> List[Dict]:
    """Run the frozen NB10 severity profile with default Ultralytics IoU."""
    severity = get_config().severity_and_cost

    if severity is None:
        raise ConfigError("Contract has no severity_and_cost section.")

    return detect_damage(image=image, model=model, conf=severity.yolo_conf,
        # Deliberately omit IoU to preserve NB10 behavior.
    )


if __name__ == "__main__":
    from src.constants import DATA_DIR
    from src.data_ingestion.image_validator import load_rgb_image

    model = load_damage_model()
    has_severity = get_config().severity_and_cost is not None

    image_dir = DATA_DIR / "processed" / "cardd_yolo" / "images" / "val"
    files = sorted(image_dir.glob("*.jpg"))[:3]

    if not files:
        raise FileNotFoundError(f"No validation images found in {image_dir}")

    for path in files:
        image = load_rgb_image(path)

        gate_boxes = detect_for_gate(image, model)

        line = (f"{path.name}: gate profile " f"{len(gate_boxes)} boxes")

        if has_severity:
            severity_boxes = detect_for_severity(image, model)
            line += (f" | severity profile " f"{len(severity_boxes)} boxes")
        print(line)
