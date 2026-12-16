"""
InsureClaim-Vision end-to-end claim assessment pipeline.

Processing flow:
    1. Validate uploaded image.
    2. Load the validated image as RGB.
    3. Run vehicle detection.
    4. Run damage classification.
    5. Run damage YOLO using the input-gate profile.
    6. Apply the frozen human-review gate policy.
    7. Run severity YOLO and severity/cost assessment only when
       the policy outcome is continue_to_severity.

Important safety rules:
    - This pipeline never approves or rejects a claim.
    - Every result remains advisory_only.
    - An adjuster must review the claim.
    - Zero damage boxes do not establish that a vehicle is undamaged.
    - Model or processing failures never become automatic clearance.

Models are loaded once when ClaimPipeline is initialized.
"""
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Dict, Optional

import torch
from PIL import Image

from src.classification.damage_classifier import (check_damage, load_damage_classifier)
from src.config import get_config
from src.constants import Outcome
from src.data_ingestion.image_validator import (ImageSource, load_rgb_image, validate_image)
from src.detection.yolo_predictor import (detect_for_gate, detect_for_severity, load_damage_model)
from src.exception import ConfigError
from src.logger import get_logger
from src.policy.gate_policy import decide
from src.preprocessing.transforms import build_classifier_transform
from src.severity.assess import assess_from_dets
from src.severity.risk_model import load_risk_model
from src.severity.severity_model import load_severity_model
from src.vehicle.vehicle_gate import (check_vehicle, load_vehicle_model)

logger = get_logger(__name__)

DISCLAIMER_PREFIX = ("Advisory only: no claim is approved or rejected by this output. ")
PROCESSING_ERROR = "processing_failed"

SAFE_ERROR_MESSAGE = ("Assessment could not be completed because of an internal " "processing error. Please retry or request manual review.")


def model_versions() -> Dict:
    """
    Return the model identifiers and thresholds used by the pipeline.

    SHA256 prefixes identify the exact verified model artifacts.
    The full checksums remain in the input-gate contract.
    """
    cfg = get_config()
    severity = cfg.severity_and_cost

    if severity is None:
        raise ConfigError("Contract has no severity_and_cost configuration.")

    try:
        ultralytics_version = metadata.version("ultralytics")
    except metadata.PackageNotFoundError as exc:
        raise ConfigError("Ultralytics package metadata is unavailable.") from exc

    return {"vehicle_gate_sha256": cfg.vehicle_gate.sha256[:12],
        "damage_classifier_sha256": cfg.damage_classifier.sha256[:12],
        "damage_yolo_sha256": cfg.damage_yolo.sha256[:12],
        "risk_model_sha256": severity.risk_sha256[:12],
        "severity_model_sha256": severity.severity_sha256[:12],
        "ultralytics": ultralytics_version,
        "risk_threshold": severity.low_below,
        "triage_high_cut": severity.high_at_or_above,
        "severity_model": "LogisticRegression 3-class (exploratory)",
    }


def _name(source: ImageSource) -> str:
    """
    Get a safe display name for the uploaded image.

    Byte-based uploads do not have a filesystem name.
    """
    if isinstance(source, (str, Path)):
        try:
            name = Path(source).name
            return name[:100] if name else "upload"
        except (TypeError, ValueError, OSError):
            return "upload"

    return "upload"


class ClaimPipeline:
    """
    Coordinates the verified InsureClaim-Vision assessment modules.

    Create one instance during application startup and reuse it for
    subsequent assessment requests.
    """

    def __init__(self, device: Optional[torch.device] = None):
        cfg = get_config()

        if cfg.severity_and_cost is None:
            raise ConfigError("Contract has no severity_and_cost section. "
                "The assessment pipeline cannot start.")

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info("Initializing InsureClaim pipeline on device: %s", self.device)

        # Load each model once.
        self.vehicle_model = load_vehicle_model()
        self.classifier = load_damage_classifier(self.device)
        self.transform = build_classifier_transform()
        self.damage_yolo = load_damage_model()
        self.risk_model = load_risk_model()
        self.severity_model = load_severity_model()

        # Store verified identifiers for every assessment.
        self.versions = model_versions()

        self.disclaimer = (DISCLAIMER_PREFIX + cfg.severity_and_cost.disclaimer)

        logger.info("InsureClaim pipeline initialized successfully.")

    def assess_severity(self, image: Image.Image) -> Dict:
        """
        Run the NB10 severity profile and downstream assessment.

        This method does not make an independent gate decision.
        The full pipeline calls it only after policy authorization.
        """
        if not isinstance(image, Image.Image):
            raise TypeError("Severity assessment requires a PIL Image.")

        boxes = detect_for_severity(image, self.damage_yolo)

        return assess_from_dets(boxes, self.risk_model, self.severity_model)

    def _error_result(self, image_name: str) -> Dict:
        """
        Build the existing strict ErrorResponse structure.

        Do not add a gate or input_check here: those fields belong
        to the successful AssessmentResponse contract.
        """
        return {"status": "error",
            "decision": "advisory_only",
            "adjuster_review_required": True,
            "image": image_name,
            "error": PROCESSING_ERROR,
            "message": SAFE_ERROR_MESSAGE,
            "model_versions": self.versions,
            "disclaimer": self.disclaimer,
        }

    def assess(self, source: ImageSource) -> Dict:
        """
        Assess one uploaded image.

        Supported input types follow ImageSource:
            - str
            - pathlib.Path
            - bytes
            - bytearray
            - io.BytesIO

        Returns either the existing successful response structure
        or the existing error response structure.
        """
        image_name = _name(source)

        try:
            # Stage 1: Image validation
            validation = validate_image(source)
            image = None
            vehicle = None
            damage = None
            gate_boxes = None

            # Stage 2: Run model signals only for valid images
            if validation.valid:
                image = load_rgb_image(source)
                vehicle = check_vehicle(image, self.vehicle_model)
                damage = check_damage(image, self.classifier, self.transform)

                gate_boxes = detect_for_gate(image, self.damage_yolo)

            # Stage 3: Frozen gate policy
            decision = decide(validation, vehicle, damage, gate_boxes)

            # Stage 4: Conditional severity assessment
            severity = None

            if decision.outcome == Outcome.CONTINUE_TO_SEVERITY:
                if image is None:
                    raise RuntimeError("Policy requested severity assessment " "without a validated image.")

                severity = self.assess_severity(image)

            # Stage 5: Successful response
            result = {"status": "ok",
                "decision": "advisory_only",
                "adjuster_review_required": True,
                "image": image_name,

                "input_check": validation.to_dict(),

                "gate": {"outcome": decision.outcome,
                    "reason": decision.reason,
                    "manual_review": decision.manual_review,
                    "vehicle": (asdict(vehicle)
                        if vehicle is not None else None),
                    "damage_classifier": (asdict(damage)
                        if damage is not None else None),
                    "yolo_gate_boxes": (len(gate_boxes)
                        if gate_boxes is not None else None),
                },

                "severity_assessment": severity,

                "model_versions": self.versions,
                "disclaimer": self.disclaimer,
            }

            return result

        except Exception:
            # Keep full traceback in internal application logs.
            logger.exception("Assessment failed for image: %s", image_name)

            # Return only the existing safe error contract.
            return self._error_result(image_name)


if __name__ == "__main__":
    import io

    from src.constants import DATA_DIR

    pipeline = ClaimPipeline()

    cardd_test = (DATA_DIR / "processed" / "cardd_yolo" / "images" / "test")
    whole_test = (DATA_DIR / "raw" / "data1a" / "validation" / "01-whole")

    cardd_files = sorted(cardd_test.glob("*.jpg"))[:4]
    whole_files = sorted(whole_test.glob("*"))[:1]

    test_files = cardd_files + whole_files

    if not test_files:
        raise FileNotFoundError("No standalone pipeline test images were found.")

    print("\nInsureClaim-Vision pipeline smoke test")
    print("-" * 75)

    for path in test_files:
        result = pipeline.assess(path)

        if result["status"] == "error":
            print(f"{path.name:20} ERROR: " f"{result['message']}")
            continue

        gate = result["gate"]

        line = (f"{path.name:20} " f"{gate['outcome']}")

        severity = result["severity_assessment"]

        if severity is not None:
            cost_estimate = severity.get("cost_estimate")

            if cost_estimate:
                plain = cost_estimate["plain"]

                line += (f" | {severity['triage_tier']}"
                    f" | {severity['severity_class']}" f" | INR {plain['low']}-{plain['high']}")
            else:
                line += (f" | {severity['detection_status']}" f" | manual review")

        print(line)

    # Invalid image smoke test
    tiny = io.BytesIO()

    Image.new("RGB", (10, 10), color=(120, 120, 120)).save(tiny, format="PNG")
    tiny.seek(0)

    result = pipeline.assess(tiny)

    if result["status"] == "ok":
        print(f"{'tiny image':20} " f"{result['gate']['outcome']}")
    else:
        print(f"{'tiny image':20} ERROR: " f"{result['message']}")

    print("-" * 75)
    print("Standalone pipeline test completed.")
