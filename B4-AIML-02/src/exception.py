import sys
from src.logger import get_logger


logger = get_logger(__name__)


def error_message_detail(error, error_detail=sys) -> str:
    """
    Builds a detailed error message with file name, line number and the error text.

    :param error: the exception (or message) that occurred
    :param error_detail: the sys module, used to read the traceback
    :return: a formatted error message string
    """
    exc_tb = error_detail.exc_info()[2] if error_detail is not None else None

    if exc_tb is None:   # raised outside an except block: no traceback available
        error_message = f"Error occurred: {str(error)}"
    else:
        while exc_tb.tb_next is not None:   # go to the innermost frame, where the error started
            exc_tb = exc_tb.tb_next
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
        error_message = (f"Error occurred in python script: [{file_name}] "
                         f"at line number [{line_number}]: {str(error)}")

    logger.error(error_message)
    return error_message


class ChurnShieldError(Exception):
    """Base exception for the ChurnShield application."""
    def __init__(self, error_message: str, error_detail=sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail)

    def __str__(self) -> str:
        return self.error_message


# Config / artifacts
class ConfigError(ChurnShieldError): """Invalid or missing configuration."""
class ArtifactNotFoundError(ConfigError): """A model, config or data artifact does not exist."""

# Data
class DataError(ChurnShieldError): """Problem with input data."""
class DatasetNotFoundError(DataError): """A dataset file is missing."""
class SchemaError(DataError): """Columns or data types are not what we expect."""
class MissingValueError(DataError): """Unexpected missing values."""

# Validation
class ValidationError(ChurnShieldError): """A validation check failed."""
class LeakageError(ValidationError): """The same customer appears in more than one split, or the target leaked into features."""

# Model
class ModelError(ChurnShieldError): """Problem with a model."""
class ModelLoadError(ModelError): """A model could not be loaded."""
class PredictionError(ModelError): """A model failed during prediction."""

# Optimization
class OptimizationError(ChurnShieldError): """Problem in the offer optimizer."""
class InfeasibleBudgetError(OptimizationError): """No valid allocation exists for these constraints."""

# Database
class DatabaseError(ChurnShieldError): """Problem with the PostgreSQL database."""

# Pipeline stages
class PipelineError(ChurnShieldError): """Failure in a pipeline stage."""
class DataIngestionError(PipelineError): """Data ingestion stage failed."""
class DataValidationError(PipelineError): """Data validation stage failed."""
class DataTransformationError(PipelineError): """Data transformation stage failed."""
class ModelTrainingError(PipelineError): """Model training stage failed."""
class ParityCheckError(ValidationError): """The src model's output differs from the notebook reference."""
class SimulationError(PipelineError): """Campaign simulation stage failed."""
class UpliftTrainingError(PipelineError): """Uplift training stage failed."""
class ExperimentError(PipelineError): """Experiment analysis stage failed."""
class PredictionExportError(PipelineError): """Prediction export stage failed."""

def wrap_error(error: Exception, exc_class=ChurnShieldError, message: str = None,
               error_detail=sys) -> ChurnShieldError:
    """
    Wraps a low-level exception in a project exception and keeps the original as the cause.
    Usage:  raise wrap_error(e, DataIngestionError, "Could not read the raw CSV") from e
    """
    new_error = exc_class(message or str(error), error_detail)
    new_error.__cause__ = error
    return new_error