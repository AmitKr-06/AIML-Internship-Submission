"""
Typed, read-only config objects for each pipeline stage.
All values come from src/constants.py, so there is one place to change them.

Usage:
    from src.config import get_data_ingestion_config
    cfg = get_data_ingestion_config()
    print(cfg.raw_data_path)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from src.constants import (
    ALLOWED_VALUES, ARTIFACTS_DIR, CATEGORICAL_COLS, CLEAN_DATA_FILE, DATA_QUALITY_REPORT_PATH,
    DROPPED_COLS, FEATURE_NAMES_PATH, FEATURES, FIGURES_DIR, ID_COL, INGESTED_DIR, MAX_BLANK_TOTAL_CHARGES,
    MIN_ROWS, NUMERIC_COLS, NUMERIC_RANGES, PREPROCESSOR_PATH, PROCESSED_DIR, RAW_COLUMNS, RAW_DATA_PATH,
    REPORTS_DIR, SEED, SENIOR_MAP, TARGET_COL, TARGET_RAW, TEST_FILE, TEST_SIZE, TRAIN_FILE, VAL_FILE,
    VAL_FRACTION_OF_TEMP, VALIDATION_REPORT_PATH, CHURN_META_SRC_PATH, CHURN_METRICS_SRC_PATH, CHURN_PIPELINE_PATH,
    CHURN_PIPELINE_SRC_PATH, CHURN_THRESHOLD, CHURN_THRESHOLD_PATH, PARITY_ATOL, XGB_PARAMS, ARMS, SIM_CAMPAIGN_FILE,
    SIM_CAMPAIGN_MULTI_FILE, SIM_DIR, SIM_PARAMS, SIM_REPORT_PATH, SIM_SRC_DIR, SIM_TRUTH_FILE, SIM_TRUTH_MULTI_FILE, SLUGS,
    TWO_MODEL_SRC_PATH, UPLIFT_CONFIG_SRC_PATH, UPLIFT_EVAL_PATH, UPLIFT_PARAMS, UPLIFT_SCORES_FILE, UPLIFT_SRC_DIR,
    X_LEARNER_SRC_PATH, BUDGETS, OFFER_COST, OFFER_NAME, OFFERS, OPT_ASSIGNMENTS_FILE, OPT_DIR, OPT_MATRIX_FILE, OPT_PARAMS,
    OPT_SRC_DIR, OPT_SUMMARY_PATH, OPTIMIZER_CONFIG_SRC_PATH,DEFAULT_OFFER, EXP_DIR, EXP_PARAMS, EXP_SRC_DIR, 
    EXP_SUMMARY_PATH, EXPERIMENT_CONFIG_SRC_PATH, CHURN_MODEL_NAME, CHURN_MODEL_VERSION, NOTEBOOK_PROCESSED_DIR,
    PREDICTIONS_FILE, PREDICTIONS_SRC_DIR
)
from src.exception import ConfigError
from src.logger import get_logger

logger = get_logger(__name__)


# Config objects (one per stage)

@dataclass(frozen=True)
class DataIngestionConfig:
    raw_data_path: Path
    ingested_dir: Path
    train_path: Path
    val_path: Path
    test_path: Path
    target_raw: str
    test_size: float            # temp in the first split
    val_fraction: float         # temp that becomes validation
    seed: int


@dataclass(frozen=True)
class DataValidationConfig:
    train_path: Path
    val_path: Path
    test_path: Path
    report_path: Path
    id_col: str
    target_raw: str
    raw_columns: List[str]
    numeric_cols: List[str]
    allowed_values: Dict[str, list]
    numeric_ranges: Dict[str, Tuple[float, float]]
    min_rows: int
    max_blank_total_charges: int


@dataclass(frozen=True)
class DataTransformationConfig:
    train_path: Path            # input: ingested (raw) splits
    val_path: Path
    test_path: Path
    processed_dir: Path         # output: cleaned splits
    clean_train_path: Path
    clean_val_path: Path
    clean_test_path: Path
    clean_all_path: Path
    quality_report_path: Path
    preprocessor_path: Path
    feature_names_path: Path
    id_col: str
    target_raw: str
    target_col: str
    numeric_cols: List[str]
    categorical_cols: List[str]
    features: List[str]
    dropped_cols: List[str]
    senior_map: Dict[int, str]

@dataclass(frozen=True)
class ModelTrainerConfig:
    train_path: Path            # cleaned splits from the transformation stage
    val_path: Path
    test_path: Path
    features: List[str]
    target_col: str
    threshold: float
    xgb_params: Dict[str, float]
    seed: int
    model_path: Path
    metadata_path: Path
    metrics_path: Path
    reference_model_path: Path          # the notebook 02 model, used only for the parity check
    reference_metadata_path: Path
    parity_atol: float


def get_model_trainer_config() -> ModelTrainerConfig:
    create_directories()
    return ModelTrainerConfig(
        train_path=PROCESSED_DIR / TRAIN_FILE,
        val_path=PROCESSED_DIR / VAL_FILE,
        test_path=PROCESSED_DIR / TEST_FILE,
        features=FEATURES,
        target_col=TARGET_COL,
        threshold=CHURN_THRESHOLD,
        xgb_params=XGB_PARAMS,
        seed=SEED,
        model_path=CHURN_PIPELINE_SRC_PATH,
        metadata_path=CHURN_META_SRC_PATH,
        metrics_path=CHURN_METRICS_SRC_PATH,
        reference_model_path=CHURN_PIPELINE_PATH,
        reference_metadata_path=CHURN_THRESHOLD_PATH,
        parity_atol=PARITY_ATOL,
    )

@dataclass(frozen=True)
class CampaignSimulationConfig:
    train_path: Path
    val_path: Path
    test_path: Path
    churn_pipeline_path: Path
    features: List[str]
    id_col: str
    target_col: str
    seed: int
    sim_params: dict
    arms: List[str]
    slugs: List[str]
    campaign_path: Path
    truth_path: Path
    campaign_multi_path: Path
    truth_multi_path: Path
    report_path: Path
    reference_campaign_path: Path      # notebook 03 files, used only for the parity check
    reference_multi_path: Path
    parity_atol: float


def get_campaign_simulation_config() -> CampaignSimulationConfig:
    create_directories()
    return CampaignSimulationConfig(
        train_path=PROCESSED_DIR / TRAIN_FILE,
        val_path=PROCESSED_DIR / VAL_FILE,
        test_path=PROCESSED_DIR / TEST_FILE,
        churn_pipeline_path=CHURN_PIPELINE_SRC_PATH,
        features=FEATURES,
        id_col=ID_COL,
        target_col=TARGET_COL,
        seed=SEED,
        sim_params=SIM_PARAMS,
        arms=ARMS,
        slugs=SLUGS,
        campaign_path=SIM_SRC_DIR / SIM_CAMPAIGN_FILE,
        truth_path=SIM_SRC_DIR / SIM_TRUTH_FILE,
        campaign_multi_path=SIM_SRC_DIR / SIM_CAMPAIGN_MULTI_FILE,
        truth_multi_path=SIM_SRC_DIR / SIM_TRUTH_MULTI_FILE,
        report_path=SIM_REPORT_PATH,
        reference_campaign_path=SIM_DIR / SIM_CAMPAIGN_FILE,
        reference_multi_path=SIM_DIR / SIM_CAMPAIGN_MULTI_FILE,
        parity_atol=PARITY_ATOL,
    )

@dataclass(frozen=True)
class UpliftTrainerConfig:
    campaign_path: Path
    truth_path: Path
    campaign_multi_path: Path
    truth_multi_path: Path
    features: List[str]
    numeric_cols: List[str]
    categorical_cols: List[str]
    id_col: str
    seed: int
    uplift_params: dict
    arms: List[str]
    slugs: List[str]
    two_model_path: Path
    x_learner_path: Path
    config_path: Path
    scores_path: Path
    eval_path: Path
    reference_scores_path: Path        # notebook 03 file, used only for the parity check
    parity_atol: float


def get_uplift_trainer_config() -> UpliftTrainerConfig:
    create_directories()
    return UpliftTrainerConfig(
        campaign_path=SIM_SRC_DIR / SIM_CAMPAIGN_FILE,
        truth_path=SIM_SRC_DIR / SIM_TRUTH_FILE,
        campaign_multi_path=SIM_SRC_DIR / SIM_CAMPAIGN_MULTI_FILE,
        truth_multi_path=SIM_SRC_DIR / SIM_TRUTH_MULTI_FILE,
        features=FEATURES,
        numeric_cols=NUMERIC_COLS,
        categorical_cols=CATEGORICAL_COLS,
        id_col=ID_COL,
        seed=SEED,
        uplift_params=UPLIFT_PARAMS,
        arms=ARMS,
        slugs=SLUGS,
        two_model_path=TWO_MODEL_SRC_PATH,
        x_learner_path=X_LEARNER_SRC_PATH,
        config_path=UPLIFT_CONFIG_SRC_PATH,
        scores_path=UPLIFT_SRC_DIR / UPLIFT_SCORES_FILE,
        eval_path=UPLIFT_EVAL_PATH,
        reference_scores_path=SIM_DIR / UPLIFT_SCORES_FILE,
        parity_atol=PARITY_ATOL,
    )

@dataclass(frozen=True)
class OfferOptimizerConfig:
    scores_path: Path
    campaign_multi_path: Path
    truth_multi_path: Path
    features: List[str]
    id_col: str
    seed: int
    offers: List[str]
    offer_name: Dict[str, str]
    offer_cost: Dict[str, float]
    budgets: List[int]
    opt_params: dict
    matrix_path: Path
    assignments_path: Path
    summary_path: Path
    config_path: Path
    reference_assignments_path: Path      # notebook 04 file, used only for the parity check


def get_offer_optimizer_config() -> OfferOptimizerConfig:
    create_directories()
    return OfferOptimizerConfig(
        scores_path=UPLIFT_SRC_DIR / UPLIFT_SCORES_FILE,
        campaign_multi_path=SIM_SRC_DIR / SIM_CAMPAIGN_MULTI_FILE,
        truth_multi_path=SIM_SRC_DIR / SIM_TRUTH_MULTI_FILE,
        features=FEATURES,
        id_col=ID_COL,
        seed=SEED,
        offers=OFFERS,
        offer_name=OFFER_NAME,
        offer_cost=OFFER_COST,
        budgets=BUDGETS,
        opt_params=OPT_PARAMS,
        matrix_path=OPT_SRC_DIR / OPT_MATRIX_FILE,
        assignments_path=OPT_SRC_DIR / OPT_ASSIGNMENTS_FILE,
        summary_path=OPT_SUMMARY_PATH,
        config_path=OPTIMIZER_CONFIG_SRC_PATH,
        reference_assignments_path=OPT_DIR / OPT_ASSIGNMENTS_FILE,
    )

@dataclass(frozen=True)
class ExperimentConfig:
    campaign_multi_path: Path
    truth_multi_path: Path
    matrix_path: Path
    assignments_path: Path
    features: List[str]
    seed: int
    slugs: List[str]
    arms: List[str]
    offers: List[str]
    offer_name: Dict[str, str]
    default_offer: str
    budgets: List[int]
    opt_params: dict
    exp_params: dict
    output_dir: Path
    summary_path: Path
    config_path: Path
    reference_summary_path: Path           # notebook 05 files, used only for the parity check
    reference_participants_path: Path

@dataclass(frozen=True)
class PredictionExportConfig:
    test_path: Path
    model_path: Path
    features: List[str]
    id_col: str
    threshold: float
    model_name: str
    model_version: str
    output_path: Path
    reference_path: Path          # notebook file, used only for the parity check


def get_prediction_export_config() -> PredictionExportConfig:
    create_directories()
    return PredictionExportConfig(
        test_path=PROCESSED_DIR / TEST_FILE,
        model_path=CHURN_PIPELINE_SRC_PATH,
        features=FEATURES,
        id_col=ID_COL,
        threshold=CHURN_THRESHOLD,
        model_name=CHURN_MODEL_NAME,
        model_version=CHURN_MODEL_VERSION,
        output_path=PREDICTIONS_SRC_DIR / PREDICTIONS_FILE,
        reference_path=NOTEBOOK_PROCESSED_DIR / PREDICTIONS_FILE,
    )

def get_experiment_config() -> ExperimentConfig:
    create_directories()
    return ExperimentConfig(
        campaign_multi_path=SIM_SRC_DIR / SIM_CAMPAIGN_MULTI_FILE,
        truth_multi_path=SIM_SRC_DIR / SIM_TRUTH_MULTI_FILE,
        matrix_path=OPT_SRC_DIR / OPT_MATRIX_FILE,
        assignments_path=OPT_SRC_DIR / OPT_ASSIGNMENTS_FILE,
        features=FEATURES,
        seed=SEED,
        slugs=SLUGS,
        arms=ARMS,
        offers=OFFERS,
        offer_name=OFFER_NAME,
        default_offer=DEFAULT_OFFER,
        budgets=BUDGETS,
        opt_params=OPT_PARAMS,
        exp_params=EXP_PARAMS,
        output_dir=EXP_SRC_DIR,
        summary_path=EXP_SUMMARY_PATH,
        config_path=EXPERIMENT_CONFIG_SRC_PATH,
        reference_summary_path=REPORTS_DIR / "ab_test_summary.csv",
        reference_participants_path=EXP_DIR / "campaign_experiment_results.csv",
    )


# Helpers

def _check_fraction(value: float, name: str) -> None:
    if not 0.0 < value < 1.0:
        raise ConfigError(f"Config value '{name}'={value} must be between 0 and 1")


def create_directories() -> None:
    """Creates every folder the pipeline writes to (safe to call many times)."""
    for folder in [INGESTED_DIR, PROCESSED_DIR, ARTIFACTS_DIR, REPORTS_DIR, FIGURES_DIR, OPT_SRC_DIR, EXP_SRC_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


# Public functions

def get_data_ingestion_config() -> DataIngestionConfig:
    _check_fraction(TEST_SIZE, "TEST_SIZE")
    _check_fraction(VAL_FRACTION_OF_TEMP, "VAL_FRACTION_OF_TEMP")
    create_directories()
    return DataIngestionConfig(
        raw_data_path=RAW_DATA_PATH,
        ingested_dir=INGESTED_DIR,
        train_path=INGESTED_DIR / TRAIN_FILE,
        val_path=INGESTED_DIR / VAL_FILE,
        test_path=INGESTED_DIR / TEST_FILE,
        target_raw=TARGET_RAW,
        test_size=TEST_SIZE,
        val_fraction=VAL_FRACTION_OF_TEMP,
        seed=SEED,
    )


def get_data_validation_config() -> DataValidationConfig:
    create_directories()
    return DataValidationConfig(
        train_path=INGESTED_DIR / TRAIN_FILE,
        val_path=INGESTED_DIR / VAL_FILE,
        test_path=INGESTED_DIR / TEST_FILE,
        report_path=VALIDATION_REPORT_PATH,
        id_col=ID_COL,
        target_raw=TARGET_RAW,
        raw_columns=RAW_COLUMNS,
        numeric_cols=NUMERIC_COLS,
        allowed_values=ALLOWED_VALUES,
        numeric_ranges=NUMERIC_RANGES,
        min_rows=MIN_ROWS,
        max_blank_total_charges=MAX_BLANK_TOTAL_CHARGES,
    )


def get_data_transformation_config() -> DataTransformationConfig:
    create_directories()
    return DataTransformationConfig(
        train_path=INGESTED_DIR / TRAIN_FILE,
        val_path=INGESTED_DIR / VAL_FILE,
        test_path=INGESTED_DIR / TEST_FILE,
        processed_dir=PROCESSED_DIR,
        clean_train_path=PROCESSED_DIR / TRAIN_FILE,
        clean_val_path=PROCESSED_DIR / VAL_FILE,
        clean_test_path=PROCESSED_DIR / TEST_FILE,
        clean_all_path=PROCESSED_DIR / CLEAN_DATA_FILE,
        quality_report_path=DATA_QUALITY_REPORT_PATH,
        preprocessor_path=PREPROCESSOR_PATH,
        feature_names_path=FEATURE_NAMES_PATH,
        id_col=ID_COL,
        target_raw=TARGET_RAW,
        target_col=TARGET_COL,
        numeric_cols=NUMERIC_COLS,
        categorical_cols=CATEGORICAL_COLS,
        features=FEATURES,
        dropped_cols=DROPPED_COLS,
        senior_map=SENIOR_MAP,
    )