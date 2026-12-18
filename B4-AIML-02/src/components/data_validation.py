import pandas as pd
from pandas import DataFrame

from src.artifact import DataIngestionArtifact, DataValidationArtifact
from src.config import DataValidationConfig, get_data_validation_config
from src.exception import ChurnShieldError, DataValidationError, wrap_error
from src.logger import get_logger
from src.utils import print_stage_summary, read_csv, save_json

logger = get_logger(__name__)

MAX_CHURN_RATE_GAP = 0.02   # churn rate may differ this much between splits (notebook 01: about 0.265 each)


class DataValidation:
    def __init__(self, ingestion_artifact: DataIngestionArtifact, config: DataValidationConfig = None):
        """
        :param ingestion_artifact: output of the data ingestion stage
        :param config: configuration for data validation
        """
        self.ingestion_artifact = ingestion_artifact
        self.config = config or get_data_validation_config()
        self.steps_done = []
        self.shapes = {}

    # ---- checks on one split: each returns a list of problems ([] = passed) ----

    def check_columns(self, df: DataFrame) -> list:
        missing = [c for c in self.config.raw_columns if c not in df.columns]
        extra = [c for c in df.columns if c not in self.config.raw_columns]
        problems = []
        if missing:
            problems.append(f"missing columns {missing}")
        if extra:
            problems.append(f"unexpected columns {extra}")
        return problems

    def check_missing(self, df: DataFrame) -> list:
        """TotalCharges is skipped here: it has its own check (blank text for brand-new customers)."""
        problems = []
        for col in df.columns:
            if col == "TotalCharges":
                continue
            n = int(df[col].isna().sum())
            if n > 0:
                problems.append(f"{col}: {n} missing values")
        return problems

    def check_duplicates(self, df: DataFrame) -> list:
        problems = []
        if df.duplicated().sum() > 0:
            problems.append(f"{int(df.duplicated().sum())} duplicate rows")
        if df[self.config.id_col].duplicated().sum() > 0:
            problems.append(f"{int(df[self.config.id_col].duplicated().sum())} duplicate {self.config.id_col}")
        return problems

    def check_allowed_values(self, df: DataFrame) -> list:
        problems = []
        for col, allowed in self.config.allowed_values.items():
            unexpected = set(df[col].dropna().unique()) - set(allowed)
            if unexpected:
                problems.append(f"{col}: unexpected values {sorted(unexpected, key=str)}")
        return problems

    def check_total_charges(self, df: DataFrame) -> list:
        """Notebook 01: 11 blank TotalCharges in the full file, all with tenure = 0. Anything else is a problem."""
        problems = []
        total = pd.to_numeric(df["TotalCharges"], errors="coerce")
        bad = total.isna()
        if bad.sum() > self.config.max_blank_total_charges:
            problems.append(f"TotalCharges: {int(bad.sum())} blank/invalid values")
        if (df.loc[bad, "tenure"] != 0).any():
            problems.append("TotalCharges: blank values for customers with tenure > 0")
        return problems

    def check_numeric_ranges(self, df: DataFrame) -> list:
        problems = []
        for col, (low, high) in self.config.numeric_ranges.items():
            values = pd.to_numeric(df[col], errors="coerce").dropna()
            n_out = int(((values < low) | (values > high)).sum())
            if n_out > 0:
                problems.append(f"{col}: {n_out} values outside [{low}, {high}]")
        return problems

    def validate_split(self, df: DataFrame) -> list:
        """Runs every check on one split."""
        problems = self.check_columns(df)
        if problems:   # the other checks need the right columns
            return problems
        problems += self.check_missing(df)
        problems += self.check_duplicates(df)
        problems += self.check_allowed_values(df)
        problems += self.check_total_charges(df)
        problems += self.check_numeric_ranges(df)
        return problems

    # ---- checks across splits ----

    def check_total_rows(self, dfs: list) -> list:
        total = sum(len(d) for d in dfs)
        if total < self.config.min_rows:
            return [f"only {total} rows in total (minimum {self.config.min_rows})"]
        return []

    def check_no_leakage(self, train_df, val_df, test_df) -> list:
        """The same customer must not be in two splits (same asserts as notebook 01)."""
        ids = {"train": set(train_df[self.config.id_col]),
               "validation": set(val_df[self.config.id_col]),
               "test": set(test_df[self.config.id_col])}
        problems = []
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
            overlap = len(ids[a] & ids[b])
            if overlap > 0:
                problems.append(f"{overlap} customers appear in both {a} and {b}")
        return problems

    def check_churn_rates(self, train_df, val_df, test_df) -> list:
        rates = [(d[self.config.target_raw] == "Yes").mean() for d in (train_df, val_df, test_df)]
        if max(rates) - min(rates) > MAX_CHURN_RATE_GAP:
            return [f"churn rates differ too much between splits: {[round(float(r), 4) for r in rates]}"]
        return []

    # ---- main method ----

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            logger.info("Data validation started")
            train_df = read_csv(self.ingestion_artifact.train_file_path)
            val_df = read_csv(self.ingestion_artifact.val_file_path)
            test_df = read_csv(self.ingestion_artifact.test_file_path)

            all_problems = []
            report = {"splits": {}}
            for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
                problems = self.validate_split(df)
                report["splits"][name] = {
                    "rows": len(df),
                    "churn_rate": round(float((df[self.config.target_raw] == "Yes").mean()), 4),
                    "problems": problems,
                }
                all_problems += [f"[{name}] {p}" for p in problems]
            self.steps_done.append(
                "Per split: columns, missing values, duplicate rows/customerID, allowed category values, "
                "TotalCharges blanks (must have tenure = 0), numeric ranges")

            cross = (self.check_total_rows([train_df, val_df, test_df])
                     + self.check_no_leakage(train_df, val_df, test_df)
                     + self.check_churn_rates(train_df, val_df, test_df))
            report["cross_split_problems"] = cross
            all_problems += cross
            self.steps_done.append(
                "Across splits: total rows, no customerID shared between splits, similar churn rates")

            validation_status = len(all_problems) == 0
            message = "; ".join(all_problems)
            report["validation_status"] = validation_status
            report["message"] = message
            save_json(report, self.config.report_path)
            self.steps_done.append(f"Saved validation report to '{self.config.report_path.name}'")

            artifact = DataValidationArtifact(
                validation_status=validation_status,
                message=message,
                validation_report_file_path=self.config.report_path,
            )
            self.shapes = {"train": train_df.shape, "validation": val_df.shape, "test": test_df.shape}
            logger.info("Data validation artifact: %s", artifact)
            return artifact
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, DataValidationError, "Data validation crashed") from e


if __name__ == "__main__":
    from src.config import get_data_ingestion_config

    ing = get_data_ingestion_config()
    ingestion_artifact = DataIngestionArtifact(ing.train_path, ing.val_path, ing.test_path, rows={})
    validation = DataValidation(ingestion_artifact)
    artifact = validation.initiate_data_validation()
    print_stage_summary("DATA VALIDATION", steps=validation.steps_done, shapes=validation.shapes)
    print("Validation status:", artifact.validation_status)
    print("Message:", artifact.message or "no problems found")