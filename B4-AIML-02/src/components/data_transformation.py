import pandas as pd
from pandas import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.artifact import DataIngestionArtifact, DataTransformationArtifact, DataValidationArtifact
from src.config import DataTransformationConfig, get_data_transformation_config
from src.exception import (ChurnShieldError, DataTransformationError, LeakageError, wrap_error)
from src.logger import get_logger
from src.utils import print_stage_summary, read_csv, save_csv, save_object

logger = get_logger(__name__)


class DataTransformation:
    def __init__(self, ingestion_artifact: DataIngestionArtifact,
                 validation_artifact: DataValidationArtifact,
                 config: DataTransformationConfig = None):
        self.ingestion_artifact = ingestion_artifact
        self.validation_artifact = validation_artifact
        self.config = config or get_data_transformation_config()
        self.steps_done = []

    def clean_data(self, df: DataFrame):
        """
        Row-wise cleaning from notebook 01 (nothing is learned from the data, so no leakage):
        TotalCharges text -> number, SeniorCitizen 0/1 -> No/Yes, Churn Yes/No -> churn 1/0.
        Returns the cleaned frame and how many TotalCharges values were filled.
        """
        df = df.copy()
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        blank = df["TotalCharges"].isna()
        if (df.loc[blank, "tenure"] != 0).any():
            raise DataTransformationError("Blank TotalCharges found for a customer with tenure > 0")
        df.loc[blank, "TotalCharges"] = 0          # tenure = 0: nothing billed yet
        df["SeniorCitizen"] = df["SeniorCitizen"].map(self.config.senior_map)
        df[self.config.target_col] = (df[self.config.target_raw] == "Yes").astype(int)
        return df, int(blank.sum())

    def select_columns(self, df: DataFrame) -> DataFrame:
        """Keeps customerID + the 17 final features + churn. Drops gender, PhoneService and the text Churn."""
        columns = [self.config.id_col] + self.config.features + [self.config.target_col]
        return df[columns]

    def get_data_transformer_object(self) -> ColumnTransformer:
        """Same preprocessing as notebook 01 Cell 14."""
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                                 ("scaler", StandardScaler())])
        categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                     ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        return ColumnTransformer([
            ("num", numeric_pipe, self.config.numeric_cols),
            ("cat", categorical_pipe, self.config.categorical_cols),
        ])

    def check_leakage(self, train_df, val_df, test_df) -> None:
        """Same asserts as notebook 01: no shared customers, and ID/target are not features."""
        ids = [set(d[self.config.id_col]) for d in (train_df, val_df, test_df)]
        if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
            raise LeakageError("The same customerID appears in more than one split")
        if self.config.id_col in self.config.features or self.config.target_col in self.config.features:
            raise LeakageError("customerID or the target is in the feature list")

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            logger.info("Data transformation started")
            if not self.validation_artifact.validation_status:
                raise DataTransformationError(
                    f"Data validation failed, transformation stopped: {self.validation_artifact.message}")

            train_raw = read_csv(self.ingestion_artifact.train_file_path)
            val_raw = read_csv(self.ingestion_artifact.val_file_path)
            test_raw = read_csv(self.ingestion_artifact.test_file_path)
            self.steps_done.append("Read the three ingested splits")

            # 1. cleaning (row-wise)
            train_df, n_train = self.clean_data(train_raw)
            val_df, n_val = self.clean_data(val_raw)
            test_df, n_test = self.clean_data(test_raw)
            self.steps_done.append(
                f"Cleaned: TotalCharges to number (blank filled with 0 where tenure = 0: "
                f"train {n_train}, val {n_val}, test {n_test}); SeniorCitizen 0/1 to No/Yes; Churn to churn 1/0")

            # 2. keep the final columns
            train_df = self.select_columns(train_df)
            val_df = self.select_columns(val_df)
            test_df = self.select_columns(test_df)
            self.steps_done.append(
                f"Kept customerID + {len(self.config.features)} features + churn "
                f"(dropped {self.config.dropped_cols}); no engineered features, as decided in notebook 02")

            # 3. leakage checks
            self.check_leakage(train_df, val_df, test_df)
            self.steps_done.append("Leakage checks passed: no shared customerID, ID and target not in features")

            # 4. preprocessing, fitted on TRAIN only
            preprocessor = self.get_data_transformer_object()
            X_train = preprocessor.fit_transform(train_df[self.config.features])
            X_val = preprocessor.transform(val_df[self.config.features])
            X_test = preprocessor.transform(test_df[self.config.features])
            feature_names = list(preprocessor.get_feature_names_out())
            self.steps_done.append(
                f"Preprocessor fitted on train only: median impute + StandardScaler for numeric, "
                f"most-frequent impute + OneHotEncoder for categorical -> {X_train.shape[1]} encoded features")
            self.steps_done.append("No resampling here (class imbalance is handled in modelling, inside CV folds)")

            # 5. save
            save_csv(train_df, self.config.clean_train_path)
            save_csv(val_df, self.config.clean_val_path)
            save_csv(test_df, self.config.clean_test_path)
            save_csv(pd.concat([train_df, val_df, test_df], ignore_index=True), self.config.clean_all_path)
            save_object(preprocessor, self.config.preprocessor_path)
            save_csv(pd.DataFrame({"feature": feature_names}), self.config.feature_names_path)

            quality = pd.DataFrame([
                {"split": name, "rows": len(d), "columns": d.shape[1],
                 "missing_cells": int(d.isna().sum().sum()),
                 "churn_rate": round(float(d[self.config.target_col].mean()), 4),
                 "total_charges_filled": n}
                for name, d, n in [("train", train_df, n_train), ("validation", val_df, n_val),
                                   ("test", test_df, n_test)]])
            save_csv(quality, self.config.quality_report_path)
            self.steps_done.append(
                f"Saved cleaned splits, clean_all, preprocessor, feature names and quality summary")

            shapes = {
                "train (clean)": train_df.shape, "validation (clean)": val_df.shape, "test (clean)": test_df.shape,
                "train (encoded)": X_train.shape, "validation (encoded)": X_val.shape, "test (encoded)": X_test.shape,
            }
            artifact = DataTransformationArtifact(
                clean_train_path=self.config.clean_train_path,
                clean_val_path=self.config.clean_val_path,
                clean_test_path=self.config.clean_test_path,
                preprocessor_path=self.config.preprocessor_path,
                feature_names_path=self.config.feature_names_path,
                shapes=shapes,
            )
            logger.info("Data transformation artifact: %s", artifact)
            return artifact
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, DataTransformationError, "Data transformation failed") from e


if __name__ == "__main__":
    from src.config import get_data_ingestion_config, get_data_validation_config
    from src.utils import read_json

    ing = get_data_ingestion_config()
    ingestion_artifact = DataIngestionArtifact(ing.train_path, ing.val_path, ing.test_path, rows={})
    val_cfg = get_data_validation_config()
    report = read_json(val_cfg.report_path)
    validation_artifact = DataValidationArtifact(report["validation_status"], report["message"], val_cfg.report_path)

    transformation = DataTransformation(ingestion_artifact, validation_artifact)
    artifact = transformation.initiate_data_transformation()
    print_stage_summary("DATA TRANSFORMATION", steps=transformation.steps_done, shapes=artifact.shapes)