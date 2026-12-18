import numpy as np
from pandas import DataFrame

from src.artifact import PredictionExportArtifact
from src.config import PredictionExportConfig, get_prediction_export_config
from src.exception import ChurnShieldError, ParityCheckError, PredictionExportError, wrap_error
from src.logger import get_logger
from src.utils import load_object, print_stage_summary, read_csv, save_csv

logger = get_logger(__name__)


class PredictionExport:
    PARITY_ATOL = 2e-6          # both files are rounded to 6 decimals

    def __init__(self, config: PredictionExportConfig = None):
        """
        Scores the held-out test split with the src churn pipeline and writes the file that the
        PostgreSQL predictions loader reads (data/predictions_src/test_predictions.csv).
        """
        self.config = config or get_prediction_export_config()
        self.steps_done = []
        self.shapes = {}

    def score(self) -> DataFrame:
        cfg = self.config
        test = read_csv(cfg.test_path)
        missing = [c for c in cfg.features + [cfg.id_col] if c not in test.columns]
        if missing:
            raise PredictionExportError(f"Test split is missing columns: {missing}")

        pipeline = load_object(cfg.model_path)
        proba = pipeline.predict_proba(test[cfg.features])[:, 1]

        preds = DataFrame({
            "customer_id": test[cfg.id_col].astype(str).values,
            "model_name": cfg.model_name,
            "model_version": cfg.model_version,
            "score_type": "holdout",                       # scored on customers the model never trained on
            "churn_probability": np.round(proba, 6),
            "threshold": cfg.threshold,
            "predicted_churn": proba >= cfg.threshold,
        })
        self.shapes["test split"] = test.shape
        self.shapes["predictions"] = preds.shape
        self.steps_done.append(f"Scored {len(preds)} held-out test customers with '{cfg.model_path.name}'")
        return preds

    def validate(self, preds: DataFrame) -> None:
        """Same rules the database loader checks, so a bad file is caught before it reaches PostgreSQL."""
        if not preds["customer_id"].is_unique:
            raise PredictionExportError("Duplicate customer IDs in predictions")
        if not preds["churn_probability"].between(0, 1).all():
            raise PredictionExportError("Churn probability outside [0, 1]")
        flagged_from_probability = preds["churn_probability"] >= self.config.threshold
        if (flagged_from_probability != preds["predicted_churn"]).mean() > 0.001:
            raise PredictionExportError("predicted_churn does not follow the threshold")
        self.steps_done.append(f"Checked: unique customers, probabilities in [0, 1], predicted_churn follows threshold {self.config.threshold}")

    def check_parity(self, preds: DataFrame) -> dict:
        """Compares with the existing notebook file (the one the database was loaded from)."""
        ref_path = self.config.reference_path
        if not ref_path.exists():
            self.steps_done.append("Notebook predictions file not found, parity check skipped")
            return {"checked": False}

        ref = read_csv(ref_path)
        result = {"checked": True, "same_ids": set(ref["customer_id"]) == set(preds["customer_id"]),
                  "reference_predicted_churn_dtype": str(ref["predicted_churn"].dtype),
                  "reference_model_name": str(ref["model_name"].iloc[0])}
        if result["same_ids"]:
            merged = preds.merge(ref, on="customer_id", suffixes=("", "_ref"))
            result["max_abs_diff"] = round(float(np.abs(merged["churn_probability"] - merged["churn_probability_ref"]).max()), 8)
            result["predicted_equal"] = bool((merged["predicted_churn"].astype(bool) == merged["predicted_churn_ref"].astype(bool)).all())
            result["threshold_equal"] = bool(np.allclose(merged["threshold"], merged["threshold_ref"]))
            result["model_name_equal"] = bool((merged["model_name"] == merged["model_name_ref"]).all())     # reported, not enforced
            result["passed"] = bool(result["max_abs_diff"] <= self.PARITY_ATOL and result["predicted_equal"]
                                    and result["threshold_equal"])
        else:
            result["passed"] = False
        return result

    def initiate_prediction_export(self) -> PredictionExportArtifact:
        try:
            cfg = self.config
            logger.info("Prediction export started")
            preds = self.score()
            self.validate(preds)
            save_csv(preds, cfg.output_path)
            self.steps_done.append(f"Saved '{cfg.output_path.name}' in the layout the database loader expects")

            summary = {"rows": len(preds), "flagged": int(preds["predicted_churn"].sum()),
                       "mean_probability": round(float(preds["churn_probability"].mean()), 4),
                       "model_name": cfg.model_name, "model_version": cfg.model_version, "threshold": cfg.threshold}
            parity = self.check_parity(preds)
            if parity["checked"]:
                self.steps_done.append(f"Parity check against the notebook predictions file: passed = {parity['passed']}")
                if not parity["passed"]:
                    raise ParityCheckError(f"Predictions differ from the notebook file: {parity}")
            return PredictionExportArtifact(cfg.output_path, self.shapes, summary, parity)
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, PredictionExportError, "Prediction export failed") from e


if __name__ == "__main__":
    export = PredictionExport()
    artifact = export.initiate_prediction_export()
    print_stage_summary("PREDICTION EXPORT", steps=export.steps_done, shapes=export.shapes)
    print("Summary:", artifact.summary)
    print("Parity :", artifact.parity)