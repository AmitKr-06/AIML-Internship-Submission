from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple


@dataclass
class DataIngestionArtifact:
    train_file_path: Path
    val_file_path: Path
    test_file_path: Path
    rows: Dict[str, int]


@dataclass
class DataValidationArtifact:
    validation_status: bool
    message: str
    validation_report_file_path: Path


@dataclass
class DataTransformationArtifact:
    clean_train_path: Path
    clean_val_path: Path
    clean_test_path: Path
    preprocessor_path: Path
    feature_names_path: Path
    shapes: Dict[str, Tuple[int, int]]

@dataclass
class ModelTrainerArtifact:
    model_path: Path
    metadata_path: Path
    metrics_path: Path
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    parity: dict

@dataclass
class CampaignSimulationArtifact:
    campaign_path: Path
    truth_path: Path
    campaign_multi_path: Path
    truth_multi_path: Path
    report_path: Path
    shapes: Dict[str, Tuple[int, int]]
    parity: dict

@dataclass
class UpliftTrainerArtifact:
    two_model_path: Path
    x_learner_path: Path
    config_path: Path
    scores_path: Path
    eval_path: Path
    shapes: dict
    evaluation: dict
    parity: dict

@dataclass
class OfferOptimizerArtifact:
    matrix_path: Path
    assignments_path: Path
    summary_path: Path
    config_path: Path
    shapes: dict
    results: dict
    parity: dict

@dataclass
class ExperimentArtifact:
    output_dir: Path
    summary_path: Path
    config_path: Path
    shapes: dict
    summary: dict
    parity: dict

@dataclass
class PredictionExportArtifact:
    predictions_path: Path
    shapes: dict
    summary: dict
    parity: dict