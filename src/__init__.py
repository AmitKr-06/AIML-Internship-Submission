"""
InsureClaim-Vision — End-to-end vehicle damage assessment pipeline.

Modules:
    - src.logger: Project-wide logging (get_logger, configure_logger)
    - src.exception: Custom exception hierarchy
"""

from src.logger import (configure_logger, get_logger)

from src.exception import (
    # Base
    InsureClaimError,
    # Config/Artifacts
    ConfigError,
    ArtifactNotFoundError,
    ChecksumMismatchError,
    # Data
    DataError,
    DatasetNotFoundError,
    InvalidImageError,
    LabelError,
    # Model
    ModelError,
    ModelLoadError,
    InferenceError,
    EmptyPredictionError,
    # Pipeline
    PipelineError,
    VehicleGateError,
    DamageClassifierError,
    DamageDetectionError,
    SeverityEstimationError,
    CostEstimationError,
    # Validation
    ValidationError,
    ContractViolationError,
    ParityCheckError,
    # Util
    wrap_error,
)

__version__ = "0.1.0"

__all__ = [
    # Logger
    "configure_logger",
    "get_logger",
    # Exceptions
    "InsureClaimError",
    "ConfigError",
    "ArtifactNotFoundError",
    "ChecksumMismatchError",
    "DataError",
    "DatasetNotFoundError",
    "InvalidImageError",
    "LabelError",
    "ModelError",
    "ModelLoadError",
    "InferenceError",
    "EmptyPredictionError",
    "PipelineError",
    "VehicleGateError",
    "DamageClassifierError",
    "DamageDetectionError",
    "SeverityEstimationError",
    "CostEstimationError",
    "ValidationError",
    "ContractViolationError",
    "ParityCheckError",
    "wrap_error",
]