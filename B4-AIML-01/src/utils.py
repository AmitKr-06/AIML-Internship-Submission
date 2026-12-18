import hashlib, json, dill, yaml
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np
from pandas import DataFrame

from src.constants import IMAGE_EXTENSIONS, PROJECT_ROOT
from src.exception import (ArtifactNotFoundError, ChecksumMismatchError, DataError)
from src.logger import get_logger


logger = get_logger(__name__)

PathLike = Union[str, Path]

# PATH HELPERS
def _ensure_parent_dir(file_path: PathLike) -> Path:
    """Create the parent directory of a file if it does not exist."""

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    return path


def resolve_path(path: PathLike) -> Path:
    """
    Resolve a path.

    Absolute paths remain absolute.
    Relative paths are resolved from PROJECT_ROOT.
    """
    if path is None:
        raise ValueError("Path cannot be None.")
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved.resolve()

# JSON UTILITIES
def read_json_file(file_path: PathLike) -> Any:
    """Read and return JSON content."""
    path = resolve_path(file_path)

    if not path.is_file():
        raise ArtifactNotFoundError(f"JSON file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as exc:
        raise DataError(f"Invalid JSON in {path}: {exc}") from exc

    except OSError as exc:
        raise DataError(f"Could not read JSON file {path}: {exc}") from exc

def write_json_file(file_path: PathLike, data: Any, indent: int = 4) -> Path:
    """Write data to a JSON file."""
    path = _ensure_parent_dir(resolve_path(file_path))

    try:
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=indent, ensure_ascii=False)
        logger.info("JSON file saved: %s", path)
        return path

    except (TypeError, ValueError, OSError) as exc:
        raise DataError(f"Could not write JSON file {path}: {exc}") from exc

# YAML UTILITIES

def read_yaml_file(file_path: PathLike) -> Any:
    """Read YAML safely."""
    path = resolve_path(file_path)
    if not path.is_file():
        raise ArtifactNotFoundError(f"YAML file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise DataError(f"Invalid YAML in {path}: {exc}") from exc
    except OSError as exc:
        raise DataError(f"Could not read YAML file {path}: {exc}") from exc


def write_yaml_file(file_path: PathLike, data: Any) -> Path:
    """Write data to a YAML file safely."""
    path = _ensure_parent_dir(resolve_path(file_path))

    try:
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)
        logger.info("YAML file saved: %s", path)
        return path

    except (yaml.YAMLError, TypeError, ValueError, OSError) as exc:
        raise DataError(f"Could not write YAML file {path}: {exc}") from exc

# SERIALIZATION UTILITIES

def load_object(file_path: PathLike) -> Any:
    """
    Load a serialized Python object.

    Only load trusted project artifacts. Dill/pickle-based files
    can execute code during deserialization.
    """
    path = resolve_path(file_path)
    if not path.is_file():
        raise ArtifactNotFoundError(f"Serialized object not found: {path}")
    try:
        with path.open("rb") as file:
            obj = dill.load(file)
        logger.info("Serialized object loaded: %s", path)
        return obj

    except Exception as exc:
        raise DataError(f"Could not load serialized object {path}: {exc}") from exc

def save_object(file_path: PathLike, obj: Any) -> Path:
    """Serialize a Python object using dill."""
    path = _ensure_parent_dir(resolve_path(file_path))

    try:
        with path.open("wb") as file:
            dill.dump(obj, file, protocol=dill.HIGHEST_PROTOCOL)
        logger.info("Serialized object saved: %s", path)
        return path

    except Exception as exc:
        raise DataError(f"Could not save serialized object {path}: {exc}") from exc

# NUMPY UTILITIES

def save_numpy_array_data(file_path: PathLike, array: np.ndarray) -> Path:
    """Save a NumPy array in .npy format."""
    path = _ensure_parent_dir(resolve_path(file_path))

    try:
        with path.open("wb") as file:
            np.save(file, np.asarray(array), allow_pickle=False)
        logger.info("NumPy array saved: %s", path)
        return path

    except (TypeError, ValueError, OSError) as exc:
        raise DataError(f"Could not save NumPy array {path}: {exc}") from exc


def load_numpy_array_data(file_path: PathLike) -> np.ndarray:
    """Load a NumPy .npy array without enabling pickle."""
    path = resolve_path(file_path)

    if not path.is_file():
        raise ArtifactNotFoundError(f"NumPy array file not found: {path}")

    try:
        with path.open("rb") as file:
            array = np.load(file, allow_pickle=False)

        if not isinstance(array, np.ndarray):
            raise DataError(f"Expected a NumPy array in {path}")

        return array
    except (ValueError, OSError) as exc:
        raise DataError(f"Could not load NumPy array {path}: {exc}") from exc

# CHECKSUM UTILITIES

def sha256_file(file_path: PathLike) -> str:
    """Calculate the SHA256 checksum of a file."""
    path = resolve_path(file_path)

    if not path.is_file():
        raise ArtifactNotFoundError(f"File not found for SHA256 calculation: {path}")
    sha256 = hashlib.sha256()

    try:
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    except OSError as exc:
        raise DataError(f"Could not calculate SHA256 for {path}: {exc}") from exc

def verify_checksum(file_path: PathLike, expected_sha256: str) -> bool:
    """
    Verify a file against an expected SHA256 checksum.

    Returns True when the checksum matches.
    Raises ChecksumMismatchError when it does not.
    """
    if not isinstance(expected_sha256, str):
        raise ValueError("Expected SHA256 must be a string.")

    expected = expected_sha256.strip().lower()

    if (len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected)):
        raise ValueError("Expected SHA256 must contain exactly 64 hexadecimal characters.")
    actual = sha256_file(file_path)
    if actual != expected:
        raise ChecksumMismatchError(f"SHA256 mismatch for {resolve_path(file_path)}. " f"Expected: {expected}; actual: {actual}")

    logger.info("SHA256 verified: %s", resolve_path(file_path))
    return True

# IMAGE UTILITIES

def list_images(directory: PathLike, recursive: bool = True) -> list:
    """
    Return image file paths from a directory.

    Supported extensions are defined in src.constants.
    """
    path = resolve_path(directory)
    if not path.is_dir():
        raise ArtifactNotFoundError(f"Image directory not found: {path}")
    iterator: Iterable[Path]
    if recursive:
        iterator = path.rglob("*")
    else:
        iterator = path.iterdir()

    images = sorted(
        file.resolve() for file in iterator if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS)

    logger.info("Found %d images in %s", len(images), path)
    return images

# PANDAS UTILITIES

def drop_columns(dataframe: DataFrame, columns: list) -> DataFrame:
    """
    Drop selected columns from a DataFrame.

    Missing columns are ignored to preserve the previous
    drop_columns behavior.
    """
    if not isinstance(dataframe, DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    if columns is None:
        raise ValueError("columns cannot be None.")

    if isinstance(columns, str):
        columns = [columns]
    return dataframe.drop(columns=list(columns), errors="ignore")
