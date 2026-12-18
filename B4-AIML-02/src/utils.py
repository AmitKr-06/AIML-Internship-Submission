import json
from pathlib import Path

import joblib
import pandas as pd

from src.exception import ArtifactNotFoundError, DataError, DatasetNotFoundError, wrap_error
from src.logger import get_logger

logger = get_logger(__name__)


def read_csv(path, **kwargs) -> pd.DataFrame:
    """Reads a CSV file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise DatasetNotFoundError(f"File not found: {path}")
    try:
        df = pd.read_csv(path, **kwargs)
    except Exception as e:
        raise wrap_error(e, DataError, f"Could not read CSV: {path}") from e
    logger.info("Read %s rows x %s columns from %s", len(df), df.shape[1], path.name)
    return df


def save_csv(df: pd.DataFrame, path) -> None:
    """Saves a DataFrame as CSV (creates the folder if needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved %s rows to %s", len(df), path.name)


def _to_python(obj):
    """Lets json handle numpy numbers and other simple objects."""
    return obj.item() if hasattr(obj, "item") else str(obj)


def save_json(data: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_to_python)
    logger.info("Saved JSON to %s", path.name)


def read_json(path) -> dict:
    path = Path(path)
    if not path.exists():
        raise ArtifactNotFoundError(f"JSON file not found: {path}")
    with open(path) as f:
        return json.load(f)


def save_object(obj, path) -> None:
    """Saves a model, pipeline or preprocessor with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved object to %s", path.name)


def load_object(path):
    path = Path(path)
    if not path.exists():
        raise ArtifactNotFoundError(f"Object file not found: {path}")
    return joblib.load(path)


def print_stage_summary(title: str, steps: list, shapes: dict = None) -> None:
    """Prints the shapes and the list of steps a stage performed."""
    print("=" * 60)
    print(title)
    print("=" * 60)
    if shapes:
        print("Shapes:")
        for name, shape in shapes.items():
            print(f"  {name:<24} {shape}")
    print("What was done:")
    for i, step in enumerate(steps, start=1):
        print(f"  {i}. {step}")