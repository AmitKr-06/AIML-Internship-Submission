"""
Damage classifier (ResNet18 EXP-03).

Reproduces Notebook 11 classifier inference:
- ResNet18 with a two-class output head.
- Class 0 = Whole, class 1 = Damaged.
- Softmax probability at index 1 is the damage score.
- Predicted class follows argmax.
- Scores in the inclusive [0.20, 0.80] band are uncertain.

This module never approves, rejects, or clears a claim.
"""

from dataclasses import dataclass
import math, torch
from typing import Callable

import torch.nn as nn
from PIL import Image
from torchvision import models

from src.config import get_config
from src.constants import ClassifierState
from src.exception import ModelLoadError, InferenceError
from src.logger import get_logger
from src.preprocessing.transforms import build_classifier_transform

logger = get_logger(__name__)

@dataclass(frozen=True)
class DamageClassifierResult:
    state: str
    prob_damaged: float

def _validate_class_mapping(cfg) -> None:
    expected = {0: "Whole", 1: "Damaged"}
    actual = cfg.class_map

    if actual != expected:
        raise ModelLoadError(f"Classifier class mapping mismatch. "
            f"Expected {expected}, received {actual}")

def load_damage_classifier(device: torch.device) -> nn.Module:
    """
    Load the trained ResNet18 checkpoint.

    The architecture and class ordering must remain identical to NB11.
    """

    cfg = get_config().damage_classifier
    _validate_class_mapping(cfg)

    try:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)

        state_dict = torch.load(cfg.weights_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device)
        model.eval()

        logger.info("Damage classifier loaded: %s on %s", cfg.weights_path, device)
        return model

    except Exception as exc:
        logger.exception("Failed to load damage classifier")
        raise ModelLoadError(f"Could not load damage classifier: {exc}") from exc


def damage_state(prob_damaged: float, uncertain_low: float, uncertain_high: float) -> str:
    """
    Convert the damage score into the NB11 classifier state.

    Inclusive uncertainty boundaries are intentional.
    Outside the band, class 0/1 follows two-class argmax.
    """

    if not all(math.isfinite(float(value)) for value in (prob_damaged, uncertain_low, uncertain_high)):
        raise ValueError("Classifier scores and thresholds must be finite.")

    if not 0.0 <= prob_damaged <= 1.0:
        raise ValueError("Damage score must be between 0 and 1.")

    if not 0.0 <= uncertain_low <= uncertain_high <= 1.0:
        raise ValueError("Invalid classifier uncertainty boundaries.")

    if uncertain_low <= prob_damaged <= uncertain_high:
        return ClassifierState.UNCERTAIN

    # Equivalent to argmax for a two-class softmax:
    # class 0 wins a tie; class 1 wins only when score > 0.5.
    return (ClassifierState.DAMAGED if prob_damaged > 0.5 else ClassifierState.WHOLE)


def check_damage(image: Image.Image, model: nn.Module, transform: Callable) -> DamageClassifierResult:
    """
    Classify the complete RGB image.

    This intentionally does not crop the vehicle. NB11 found that
    full-image inference performed better than vehicle-crop inference.
    """
    if not isinstance(image, Image.Image):
        raise InferenceError("Damage classifier expects a PIL image.")

    if model is None or transform is None:
        raise InferenceError("Classifier model and transform are required.")

    cfg = get_config().damage_classifier

    try:
        _validate_class_mapping(cfg)

        # Enforce the same RGB input convention as Notebook 11.
        rgb_image = image.convert("RGB")

        try:
            device = next(model.parameters()).device
        except StopIteration as exc:
            raise InferenceError("Classifier model has no parameters.") from exc

        tensor = transform(rgb_image)

        if not isinstance(tensor, torch.Tensor):
            raise InferenceError("Classifier transform must return a tensor.")

        if tensor.ndim != 3 or tuple(tensor.shape) != (3, 224, 224):
            raise InferenceError(
                f"Unexpected transformed image shape: {tuple(tensor.shape)}")

        if not torch.isfinite(tensor).all():
            raise InferenceError("Transformed image contains non-finite values.")

        batch = tensor.unsqueeze(0).to(device)
        model.eval()

        with torch.inference_mode():
            logits = model(batch)
            if not isinstance(logits, torch.Tensor):
                raise InferenceError("Classifier did not return a tensor.")

            if tuple(logits.shape) != (1, 2):
                raise InferenceError(f"Expected classifier output shape (1, 2), "
                    f"received {tuple(logits.shape)}")

            if not torch.isfinite(logits).all():
                raise InferenceError("Classifier returned non-finite logits.")

            probabilities = torch.softmax(logits, dim=1)[0]

        # Exact NB11 score and class selection.
        predicted_class = int(torch.argmax(probabilities).item())
        prob_damaged = float(probabilities[1].item())

        if not 0.0 <= prob_damaged <= 1.0:
            raise InferenceError("Invalid damage probability.")

        if predicted_class not in cfg.class_map:
            raise InferenceError(f"Unexpected predicted class index: {predicted_class}")

        state = damage_state(prob_damaged, cfg.uncertain_low, cfg.uncertain_high)

        return DamageClassifierResult(state=state, prob_damaged=prob_damaged)

    except InferenceError:
        raise

    except Exception as exc:
        logger.exception("Damage classifier inference failed")
        raise InferenceError(f"Damage classifier inference failed: {exc}") from exc


if __name__ == "__main__":
    from src.constants import DATA_DIR
    from src.data_ingestion.image_validator import load_rgb_image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_damage_classifier(device)
    transform = build_classifier_transform()

    print("Device:", device)

    for folder in ("00-damage", "01-whole"):
        folder_path = DATA_DIR / "raw" / "data1a" / "validation" / folder
        images = sorted(folder_path.glob("*"))
        if not images:
            print("No images found:", folder_path)
            continue

        path = images[0]
        result = check_damage(load_rgb_image(path), model, transform)

        print(f"{folder:12} {path.name:25} "
            f"state={result.state:10} "
            f"prob_damaged={result.prob_damaged:.6f}")

    print("Damage classifier standalone check completed.")
