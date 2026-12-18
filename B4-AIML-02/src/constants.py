"""
Fixed names, paths, column lists and settings for ChurnShield.
Values come from notebooks 01 to 05, so the src pipeline reproduces the notebook results.
Tunable settings live in params.yaml, so DVC can track them.
"""

from pathlib import Path

import yaml

PROJECT_NAME = "ChurnShield"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

with open(PROJECT_ROOT / "params.yaml") as f:
    PARAMS = yaml.safe_load(f)

SEED = PARAMS["base"]["seed"]


# Folders
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INGESTED_DIR = DATA_DIR / "ingested"                       # raw rows after the split, nothing cleaned yet
PROCESSED_DIR = DATA_DIR / "processed_src"                 # cleaned data from the src pipeline
NOTEBOOK_PROCESSED_DIR = DATA_DIR / "processed"            # notebook files, used only for the parity check
SIM_DIR = DATA_DIR / "campaign_simulation"                 # notebook 03 outputs
SIM_SRC_DIR = DATA_DIR / "campaign_simulation_src"         # src pipeline outputs
UPLIFT_SRC_DIR = DATA_DIR / "uplift_src"
OPT_DIR = DATA_DIR / "optimization"                        # notebook 04 outputs
OPT_SRC_DIR = DATA_DIR / "optimization_src"
EXP_DIR = DATA_DIR / "experiments"                         # notebook 05 outputs
EXP_SRC_DIR = DATA_DIR / "experiments_src"
PREDICTIONS_SRC_DIR = DATA_DIR / "predictions_src"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


# Data files and data-stage outputs
RAW_DATA_FILE = "telco_churn.csv"
RAW_DATA_PATH = RAW_DIR / RAW_DATA_FILE

TRAIN_FILE = "train.csv"
VAL_FILE = "validation.csv"                       # same file names as the notebooks
TEST_FILE = "test.csv"
CLEAN_DATA_FILE = "clean_data.csv"
PREDICTIONS_FILE = "test_predictions.csv"

VALIDATION_REPORT_PATH = REPORTS_DIR / "data_validation_report.json"
DATA_QUALITY_REPORT_PATH = REPORTS_DIR / "transformation_summary.csv"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor_src.joblib"
FEATURE_NAMES_PATH = ARTIFACTS_DIR / "feature_names_src.csv"


# Churn model
CHURN_MODEL_NAME = PARAMS["model"]["name"]
CHURN_MODEL_VERSION = PARAMS["model"]["version"]
CHURN_THRESHOLD = PARAMS["model"]["threshold"]
XGB_PARAMS = PARAMS["model"]["xgb"]
PARITY_ATOL = PARAMS["model"]["parity_atol"]

CHURN_PIPELINE_SRC_PATH = ARTIFACTS_DIR / "churn_pipeline_src.pkl"
CHURN_META_SRC_PATH = ARTIFACTS_DIR / "churn_threshold_src.json"
CHURN_METRICS_SRC_PATH = REPORTS_DIR / "churn_metrics_src.json"


# Artifacts saved by the notebooks (used only for parity checks)
CHURN_PIPELINE_PATH = ARTIFACTS_DIR / "churn_pipeline.pkl"        # notebook 02, preprocessing inside
CHURN_THRESHOLD_PATH = ARTIFACTS_DIR / "churn_threshold.json"     # notebook 02: features + threshold
TWO_MODEL_PATH = ARTIFACTS_DIR / "two_model_uplift.pkl"           # notebook 03
X_LEARNER_PATH = ARTIFACTS_DIR / "x_learner.pkl"                  # notebook 03
UPLIFT_CONFIG_PATH = ARTIFACTS_DIR / "uplift_model_config.json"   # notebook 03
OPTIMIZER_CONFIG_PATH = ARTIFACTS_DIR / "optimizer_config.json"   # notebook 04


# Columns
ID_COL = "customerID"
TARGET_RAW = "Churn"                              # "Yes" / "No" in the raw file
TARGET_COL = "churn"                              # 1 / 0 after cleaning

# All 21 columns of the raw IBM Telco file, in file order
RAW_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

# TotalCharges is text in the raw file (11 blank values, all with tenure = 0)
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# SeniorCitizen is 0/1 in the raw file and mapped to No/Yes during cleaning
SENIOR_MAP = {0: "No", 1: "Yes"}

CATEGORICAL_COLS = [
    "SeniorCitizen", "Partner", "Dependents", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]

# Notebook 01 tested these and found no signal (chi2 and paired-AUC drop tests)
DROPPED_COLS = ["gender", "PhoneService"]

# The final churn model uses these 17 original features
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS


# Data validation rules
YES_NO = ["Yes", "No"]
YES_NO_NO_INTERNET = ["Yes", "No", "No internet service"]

# Allowed values for each categorical column of the RAW file
ALLOWED_VALUES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": YES_NO_NO_INTERNET,
    "OnlineBackup": YES_NO_NO_INTERNET,
    "DeviceProtection": YES_NO_NO_INTERNET,
    "TechSupport": YES_NO_NO_INTERNET,
    "StreamingTV": YES_NO_NO_INTERNET,
    "StreamingMovies": YES_NO_NO_INTERNET,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
    "Churn": YES_NO,
}

# Loose limits, only to catch broken data (the real data is inside these)
NUMERIC_RANGES = {
    "tenure": (0, 100),
    "MonthlyCharges": (0, 200),
    "TotalCharges": (0, 20000),
}

MIN_ROWS = 1000                  # a file smaller than this is probably wrong
MAX_BLANK_TOTAL_CHARGES = 20     # the raw file has 11, all with tenure = 0

# Split (stratified 70 / 15 / 15)
TEST_SIZE = PARAMS["ingestion"]["test_size"]
VAL_FRACTION_OF_TEMP = PARAMS["ingestion"]["val_fraction"]


# Offers and campaign settings (notebook 04). ILLUSTRATIVE values, not real prices.
OFFERS = ["d10", "d20", "upg"]
OFFER_NAME = {"d10": "10% discount", "d20": "20% discount", "upg": "service upgrade"}
DEFAULT_OFFER = "d20"

OPT_PARAMS = PARAMS["optimization"]
OFFER_COST = OPT_PARAMS["offer_cost"]               # Rs per customer contacted (illustrative)
BUDGETS = OPT_PARAMS["budgets"]                     # Rs

OPT_MATRIX_FILE = "customer_offer_matrix.csv"
OPT_ASSIGNMENTS_FILE = "optimized_assignments.csv"
OPT_SUMMARY_PATH = REPORTS_DIR / "optimization_summary_src.json"
OPTIMIZER_CONFIG_SRC_PATH = ARTIFACTS_DIR / "optimizer_config_src.json"


# Campaign simulation (notebook 03)
SIM_PARAMS = PARAMS["simulation"]
SIM_CAMPAIGN_FILE = "synthetic_campaign.csv"
SIM_TRUTH_FILE = "simulation_truth.csv"
SIM_CAMPAIGN_MULTI_FILE = "synthetic_campaign_multi_arm.csv"
SIM_TRUTH_MULTI_FILE = "simulation_truth_multi_arm.csv"
SIM_REPORT_PATH = REPORTS_DIR / "campaign_simulation_summary.json"

ARMS = ["control"] + [OFFER_NAME[o] for o in OFFERS]   # control, 10% discount, 20% discount, service upgrade
SLUGS = ["control"] + OFFERS                           # control, d10, d20, upg


# Uplift models (notebook 03)
UPLIFT_PARAMS = PARAMS["uplift"]
UPLIFT_SCORES_FILE = "customer_uplift_scores.csv"
TWO_MODEL_SRC_PATH = ARTIFACTS_DIR / "two_model_uplift_src.pkl"
X_LEARNER_SRC_PATH = ARTIFACTS_DIR / "x_learner_src.pkl"
UPLIFT_CONFIG_SRC_PATH = ARTIFACTS_DIR / "uplift_model_config_src.json"
UPLIFT_EVAL_PATH = REPORTS_DIR / "uplift_evaluation_src.json"


# Experiments (notebook 05)
EXP_PARAMS = PARAMS["experiments"]
EXP_SUMMARY_PATH = REPORTS_DIR / "experiments_summary_src.json"
EXPERIMENT_CONFIG_SRC_PATH = ARTIFACTS_DIR / "experiment_config_src.json"


# Database
DB_NAME = "churnshield_db"
DB_SCHEMA = "churnshield"
ENV_DATABASE_URL = "DATABASE_URL"   # read from the .env file

# Every table and result must say where its data comes from
DATA_SOURCE_REAL = "ibm_telco_sample"     # same label as the customers table
DATA_SOURCE_SIMULATED = "simulated"
DATA_SOURCE_ILLUSTRATIVE = "illustrative"