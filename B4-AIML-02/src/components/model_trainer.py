import numpy as np
import sklearn
import xgboost
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.artifact import ModelTrainerArtifact
from src.components.data_transformation import DataTransformation
from src.config import ModelTrainerConfig, get_model_trainer_config
from src.exception import ChurnShieldError, ModelTrainingError, ParityCheckError, wrap_error
from src.logger import get_logger
from src.utils import load_object, print_stage_summary, read_csv, read_json, save_json, save_object

logger = get_logger(__name__)


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig = None):
        """
        Trains the final churn model of notebook 02: tuned XGBoost on the 17 original features.
        The hyper-parameters are the locked result of the notebook search (see params.yaml).
        """
        self.config = config or get_model_trainer_config()
        self.steps_done = []
        self.shapes = {}

    def load_split(self, path):
        df = read_csv(path)
        return df[self.config.features], df[self.config.target_col]

    def build_pipeline(self) -> Pipeline:
        """Preprocessor + XGBoost in one pipeline (same layout as notebook 02 make_pipe)."""
        # reuse the preprocessor from the transformation stage so training and data prep cannot drift apart
        preprocessor = DataTransformation(None, None).get_data_transformer_object()
        model = XGBClassifier(eval_metric="aucpr", tree_method="hist",
                              random_state=self.config.seed, n_jobs=1,   # n_jobs=1 as in the notebook search
                              **self.config.xgb_params)
        return Pipeline([("pre", preprocessor), ("model", model)])

    def evaluate(self, y_true, proba) -> dict:
        pred = (proba >= self.config.threshold).astype(int)
        return {
            "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, pred)), 4),
            "f1": round(float(f1_score(y_true, pred)), 4),
            "accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "brier": round(float(brier_score_loss(y_true, proba)), 4),
            "flagged": int(pred.sum()),
        }

    def check_parity(self, pipeline: Pipeline, X_test) -> dict:
        """Compares our predictions with the notebook 02 model on the same test rows."""
        if not self.config.reference_model_path.exists():
            self.steps_done.append("Notebook model not found, parity check skipped")
            return {"checked": False}

        reference = load_object(self.config.reference_model_path)
        diff = np.abs(pipeline.predict_proba(X_test)[:, 1] - reference.predict_proba(X_test)[:, 1])
        result = {"checked": True, "max_abs_diff": round(float(diff.max()), 6),
                  "mean_abs_diff": round(float(diff.mean()), 6)}
        if self.config.reference_metadata_path.exists():
            result["notebook_test_pr_auc"] = read_json(self.config.reference_metadata_path)["test_metrics"]["pr_auc"]
        return result

    def initiate_model_training(self) -> ModelTrainerArtifact:
        try:
            logger.info("Model training started")
            X_train, y_train = self.load_split(self.config.train_path)
            X_val, y_val = self.load_split(self.config.val_path)
            X_test, y_test = self.load_split(self.config.test_path)
            self.shapes = {"X_train": X_train.shape, "X_val": X_val.shape, "X_test": X_test.shape}
            self.steps_done.append(f"Loaded cleaned splits, {len(self.config.features)} input features")

            pipeline = self.build_pipeline()
            pipeline.fit(X_train, y_train)
            self.steps_done.append("Fitted pipeline on train only: preprocessor + XGBoost with the locked notebook parameters")

            val_metrics = self.evaluate(y_val, pipeline.predict_proba(X_val)[:, 1])
            test_metrics = self.evaluate(y_test, pipeline.predict_proba(X_test)[:, 1])
            self.steps_done.append(f"Scored validation and test at threshold {self.config.threshold} (no new tuning)")

            save_object(pipeline, self.config.model_path)
            save_json({"threshold": self.config.threshold,
                       "model": "XGB tuned (locked parameters from notebook 02)",
                       "features": self.config.features,
                       "xgb_params": self.config.xgb_params,
                       "validation_metrics": val_metrics, "test_metrics": test_metrics,
                       "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
                       "data_source": "ibm_telco"}, self.config.metadata_path)
            save_json({"validation": val_metrics, "test": test_metrics}, self.config.metrics_path)
            self.steps_done.append("Saved pipeline, metadata and metrics")

            parity = self.check_parity(pipeline, X_test)
            if parity["checked"]:
                self.steps_done.append(f"Parity check against the notebook model: max abs difference {parity['max_abs_diff']}")
                if parity["max_abs_diff"] > self.config.parity_atol:
                    raise ParityCheckError(
                        f"Predictions differ from the notebook model by up to {parity['max_abs_diff']} "
                        f"(allowed {self.config.parity_atol}). Check sklearn / xgboost versions and the row order of the splits.")

            return ModelTrainerArtifact(self.config.model_path, self.config.metadata_path,
                                        self.config.metrics_path, val_metrics, test_metrics, parity)
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, ModelTrainingError, "Model training failed") from e


if __name__ == "__main__":
    trainer = ModelTrainer()
    artifact = trainer.initiate_model_training()
    print_stage_summary("MODEL TRAINING (churn)", steps=trainer.steps_done, shapes=trainer.shapes)
    print("Validation metrics:", artifact.val_metrics)
    print("Test metrics      :", artifact.test_metrics)
    print("Parity            :", artifact.parity)