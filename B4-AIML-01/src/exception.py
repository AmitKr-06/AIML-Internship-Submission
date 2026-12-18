import sys
import traceback
from typing import Optional, Type

from src.logger import get_logger

logger = get_logger(__name__)

# ERROR MESSAGE FORMATTING

def error_message_detail(error: BaseException, error_detail=sys) -> str:
    """
    Build a readable error message containing the source file,
    line number, function name, and original exception.

    If no active traceback exists, return a useful fallback message.
    """

    error_type = type(error).__name__
    error_text = str(error)

    try:
        exc_type, exc_value, exc_tb = error_detail.exc_info()
    except (AttributeError, TypeError):
        exc_tb = getattr(error, "__traceback__", None)

    # Prefer the traceback attached to the exception itself.
    if exc_tb is None:
        exc_tb = getattr(error, "__traceback__", None)

    if exc_tb is None:
        return f"{error_type}: {error_text}"

    frames = traceback.extract_tb(exc_tb)

    if not frames:
        return f"{error_type}: {error_text}"

    last_frame = frames[-1]

    return (f"Error in file [{last_frame.filename}] " f"at line [{last_frame.lineno}] "
        f"in function [{last_frame.name}]: "f"{error_type}: {error_text}")

# BASE PROJECT EXCEPTION

class InsureClaimError(Exception):
    """Base exception for the InsureClaim-Vision project."""

    def __init__(self, error_message: str, error_detail=sys) -> None:
        self.error_message = str(error_message)
        self.error_detail = error_detail

        super().__init__(self.error_message)

    def __str__(self) -> str:
        return self.error_message

# CONFIGURATION AND ARTIFACT ERRORS

class ConfigError(InsureClaimError): """Invalid or incomplete project configuration."""

class ArtifactNotFoundError(InsureClaimError): """Required model or configuration artifact is missing."""

class ChecksumMismatchError(InsureClaimError): """Artifact checksum does not match the contract."""

# DATA AND INPUT ERRORS

class DataError(InsureClaimError): """General data processing error."""
class DatasetNotFoundError(DataError): """Required dataset could not be found."""

class InvalidImageError(DataError): """Uploaded image is invalid or unsupported."""

class LabelError(DataError): """Invalid or inconsistent label information."""

# MODEL ERRORS

class ModelError(InsureClaimError): """General model-related error."""

class ModelLoadError(ModelError): """A model could not be loaded."""

class InferenceError(ModelError):  """Model inference failed."""

class EmptyPredictionError(InferenceError): """Model returned no usable predictions."""
# PIPELINE ERRORS

class PipelineError(InsureClaimError): """General claim assessment pipeline error."""

class VehicleGateError(PipelineError): """Vehicle presence screening failed."""

class DamageClassifierError(PipelineError): """Damage classification failed."""

class DamageDetectionError(PipelineError): """Damage localization or detection failed."""

class SeverityEstimationError(PipelineError): """Severity or damage-risk estimation failed."""

class CostEstimationError(PipelineError): """Repair-cost estimation failed."""

# VALIDATION AND CONTRACT ERRORS

class ValidationError(InsureClaimError): """Input or output validation failed."""

class ContractViolationError(ConfigError): """Configuration disagrees with a frozen project contract."""

class ParityCheckError(InsureClaimError): """Runtime output differs from the validated reference output."""
# ERROR WRAPPING

def wrap_error(error: BaseException, exc_class: Type[InsureClaimError] = InsureClaimError,
    message: Optional[str] = None, error_detail=sys) -> InsureClaimError:
    """
    Convert an existing exception into a project-specific exception.

    The original exception is retained as the cause when raised with
    `raise ... from error`.

    Example:
        try:
            ...
        except Exception as exc:
            raise wrap_error(exc, exc_class=ModelLoadError,
                message="Could not load damage classifier",
            ) from exc
    """

    if not isinstance(exc_class, type) or not issubclass(exc_class, InsureClaimError):
        raise TypeError("exc_class must be an InsureClaimError subclass.")

    detail = error_message_detail(error, error_detail)

    if message:
        formatted_message = f"{message}: {detail}"
    else:
        formatted_message = detail

    return exc_class(formatted_message)
