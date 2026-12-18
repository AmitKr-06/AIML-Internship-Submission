from pathlib import Path

# 1. PROJECT DIRECTORY STRUCTURE

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_METRICS_DIR = REPORTS_DIR / "metrics"
LOGS_DIR = PROJECT_ROOT / "logs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
API_DIR = PROJECT_ROOT / "api"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
TESTS_DIR = PROJECT_ROOT / "tests"

# Main configuration
INPUT_GATE_CONTRACT_PATH = CONFIGS_DIR / "input_gate_contract.json"
PIPELINE_CONFIG_PATH = CONFIGS_DIR / "pipeline_config.json"

# Optional environment variable for alternate contract path
ENV_CONTRACT_PATH = "INSURECLAIM_CONTRACT"

# 2. SUPPORTED INPUT IMAGE FORMATS

IMAGE_EXTENSIONS = frozenset({".jpg",".jpeg",".png",".webp",".bmp",".mpo",})

SUPPORTED_IMAGE_FORMATS = frozenset({"JPEG","MPO","PNG","WEBP","BMP"})

# 3. CONTRACT SECTION NAMES

CONTRACT_VEHICLE_GATE = "vehicle_gate"
CONTRACT_DAMAGE_CLASSIFIER = "damage_classifier"
CONTRACT_DAMAGE_YOLO = "damage_yolo"
CONTRACT_POLICY = "policy"
CONTRACT_SEVERITY_AND_COST = "severity_and_cost"
CONTRACT_ENVIRONMENT = "environment"

# 4. VEHICLE DETECTION CONSTANTS

# COCO class IDs used by the vehicle presence detector.
COCO_VEHICLE_CLASS_IDS = {"car": 2,"motorcycle": 3,"bus": 5,"truck": 7}

# 5. DAMAGE CLASSIFICATION CONSTANTS

# ResNet18 class mapping from Notebook 04.
CLASSIFIER_CLASS_MAP = {0: "Whole",1: "Damaged"}

# ResNet18 preprocessing from Notebook 03.
CLASSIFIER_RESIZE = 256
CLASSIFIER_CROP = 224

RESNET_RESIZE = CLASSIFIER_RESIZE
RESNET_INPUT_SIZE = CLASSIFIER_CROP

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# 6. DAMAGE DETECTION CONSTANTS

# CarDD damage classes from Notebook 07/08.
EXPECTED_DAMAGE_CLASSES = ("dent","scratch","crack","glass shatter","lamp broken","tire flat")

# YOLO inference image size.
YOLO_IMGSZ = 640

# 7. SEVERITY AND COST CONSTANTS

SEVERITY_LABELS = ("minor","moderate","severe")

N_SEVERITY_FEATURES = 24

# Notebook 10 triage output labels.
TRIAGE_TIERS = ("low_risk_preliminary","human_review","priority_inspection",)

# Currency used by the illustrative repair-cost estimator.
DEFAULT_CURRENCY = "INR"

# 8. VEHICLE DETECTION STATES

class VehicleState:
    ABSENT = "absent"
    UNCERTAIN = "uncertain"
    PRESENT = "present"

# 9. CLASSIFIER STATES

class ClassifierState:
    DAMAGED = "damaged"
    WHOLE = "whole"
    UNCERTAIN = "uncertain"


# 10. INPUT-GATE AND PIPELINE OUTCOMES

class Outcome:
    """Decision-policy outcomes returned by the assessment pipeline."""

    CONTINUE_TO_SEVERITY = "continue_to_severity"
    REQUEST_SUITABLE_VEHICLE_IMAGE = ("request_suitable_vehicle_image")

    INVALID_IMAGE_REQUEST_NEW_UPLOAD = ("invalid_image_request_new_upload")

    NO_DAMAGE_SUSPECTED = "no_damage_suspected"
    NO_DAMAGE_DETECTED_MANUAL_REVIEW = ("no_damage_detected_manual_review")

    MANUAL_REVIEW = "manual_review"
    MANUAL_REVIEW_NO_VEHICLE_BUT_DAMAGE_SIGNAL = ("manual_review_no_vehicle_but_damage_signal")

    MODEL_DISAGREEMENT_MANUAL_REVIEW = ("model_disagreement_manual_review")

    DETECTION_UNCERTAINTY_MANUAL_REVIEW = ("detection_uncertainty_manual_review")

    CLASSIFIER_UNCERTAIN_MANUAL_REVIEW = ("classifier_uncertain_manual_review")


# Valid pipeline outcomes.
ALL_OUTCOMES = frozenset(value for key, value in vars(Outcome).items() if key.isupper())

# 11. FRAUD SCREENING STATUS

class FraudStatus:
    """
    Fraud screening outcomes.

    These are investigation signals, not proof of fraud.
    """

    NO_RULE_TRIGGERED = "no_rule_triggered"
    REVIEW_REQUIRED = "review_required"
    INSUFFICIENT_INFORMATION = "insufficient_information"

# 12. DEFAULT INPUT VALIDATION LIMITS

DEFAULT_MIN_IMAGE_SIDE = 64
DEFAULT_MIN_GRAYSCALE_STD = 3.0

DEFAULT_MAX_IMAGE_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 60_000_000


# 13. MODEL INFERENCE DEFAULTS

# These are reference defaults only.
# The validated runtime values will come from the contract.

DEFAULT_VEHICLE_CONFIDENCE = 0.20
DEFAULT_VEHICLE_UNCERTAIN_BELOW = 0.30

DEFAULT_DAMAGE_CLASSIFIER_UNCERTAIN_BAND = (0.20, 0.80)

DEFAULT_DAMAGE_YOLO_CONFIDENCE = 0.25
DEFAULT_DAMAGE_YOLO_IOU = 0.45

DEFAULT_SEVERITY_YOLO_CONFIDENCE = 0.30

# 14. SAFETY AND DECISION POLICY

DEFAULT_ALLOW_NO_DAMAGE_AUTOCLEAR = False
DEFAULT_AUTOMATIC_CLAIM_APPROVAL = False
DEFAULT_AUTOMATIC_CLAIM_REJECTION = False

DEFAULT_ADJUSTER_REVIEW_REQUIRED = True

# 15. PROJECT METADATA
DEFAULT_MODEL_DEVICE = "auto"
