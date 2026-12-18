import numpy as np
import sklearn
import xgboost
import econml
from econml.metalearners import XLearner
from pandas import DataFrame
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from src.artifact import UpliftTrainerArtifact
from src.config import UpliftTrainerConfig, get_uplift_trainer_config
from src.exception import ChurnShieldError, ParityCheckError, UpliftTrainingError, wrap_error
from src.logger import get_logger
from src.utils import load_object, print_stage_summary, read_csv, save_csv, save_json, save_object

logger = get_logger(__name__)


class UpliftTrainer:
    def __init__(self, config: UpliftTrainerConfig = None):
        """
        Trains the uplift learners of notebook 03 on the simulated campaigns:
        Two-Model (LR, XGB), EconML X-Learner, and the per-offer models of the four-arm campaign.
        The learners only see the features, treatment and outcome (never the hidden truth).
        """
        self.config = config or get_uplift_trainer_config()
        self.steps_done = []
        self.shapes = {}

    # Load data 

    def load_data(self):
        cfg = self.config
        camp, truth = read_csv(cfg.campaign_path), read_csv(cfg.truth_path)
        camp4, truth4 = read_csv(cfg.campaign_multi_path), read_csv(cfg.truth_multi_path)
        ids = camp[cfg.id_col].values
        for name, d in [("truth", truth), ("multi-arm campaign", camp4), ("multi-arm truth", truth4)]:
            if not (ids == d[cfg.id_col].values).all():
                raise UpliftTrainingError(f"Customer order of '{name}' differs from the single-offer campaign")
        self.steps_done.append(f"Loaded the simulated campaigns: single offer {camp.shape}, four-arm {camp4.shape}")
        return camp, truth, camp4, truth4

    def build_preprocessor(self, camp: DataFrame, is_train) -> ColumnTransformer:
        """Scaler + one-hot, fitted on TRAIN rows only (same as notebook 03 Cell 8)."""
        cfg = self.config
        pre = ColumnTransformer([
            ("n", StandardScaler(), cfg.numeric_cols),
            ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cfg.categorical_cols),
        ])
        pre.fit(camp.loc[is_train, cfg.features])
        return pre

    # model builders (settings come from params.yaml) 

    def make_lr(self):
        return LogisticRegression(**self.config.uplift_params["two_model_lr"])

    def make_xgb_classifier(self):
        return XGBClassifier(eval_metric="logloss", tree_method="hist", random_state=self.config.seed,
                             n_jobs=-1, **self.config.uplift_params["xgb_classifier"])

    def make_xlearner(self):
        p = self.config.uplift_params
        outcome = XGBRegressor(objective="binary:logistic", tree_method="hist", random_state=self.config.seed,
                               n_jobs=-1, **p["xlearner_outcome"])
        effect = XGBRegressor(tree_method="hist", random_state=self.config.seed, n_jobs=-1, **p["xlearner_effect"])
        # randomized campaign: the treated share is known, so use the constant instead of learning it
        return XLearner(models=outcome, cate_models=effect, propensity_model=DummyClassifier(strategy="prior"))

    # two-model helpers 

    @staticmethod
    def fit_two_model(make_model, X, t, y) -> dict:
        """One outcome model for control customers, one for treated customers."""
        return {"control": make_model().fit(X[t == 0], y[t == 0]),
                "treated": make_model().fit(X[t == 1], y[t == 1])}

    @staticmethod
    def two_model_uplift(models: dict, X):
        """uplift = P(retain | treated) - P(retain | control)"""
        return models["treated"].predict_proba(X)[:, 1] - models["control"].predict_proba(X)[:, 1]

    # training 

    def train_single_offer(self, Xp, camp: DataFrame, is_train):
        t, y = camp["treatment"].values, camp["retained"].values
        Xtr, ttr, ytr = Xp[is_train], t[is_train], y[is_train]

        two_model = {"LR": self.fit_two_model(self.make_lr, Xtr, ttr, ytr),
                     "XGB": self.fit_two_model(self.make_xgb_classifier, Xtr, ttr, ytr)}
        tau = {f"Two-Model {name}": self.two_model_uplift(m, Xp) for name, m in two_model.items()}

        xlearner = self.make_xlearner().fit(ytr, ttr, X=Xtr)
        tau["X-Learner"] = xlearner.effect(Xp).ravel()

        self.shapes["train treated / control"] = (int(ttr.sum()), int((1 - ttr).sum()))
        return two_model, xlearner, tau

    def train_per_offer(self, Xp, camp4: DataFrame, is_train):
        """One model pair per offer, each offer compared with control (four-arm campaign)."""
        t4, y4 = camp4["arm_id"].values, camp4["retained"].values
        lr_models, xl_models, est_lr, est_xl = {}, {}, {}, {}
        for a, arm in enumerate(self.config.arms[1:], start=1):
            sel = is_train & np.isin(t4, [0, a])
            Xs, ts, ys = Xp[sel], (t4[sel] == a).astype(int), y4[sel]
            lr_models[arm] = self.fit_two_model(self.make_lr, Xs, ts, ys)
            xl_models[arm] = self.make_xlearner().fit(ys, ts, X=Xs)
            est_lr[arm] = self.two_model_uplift(lr_models[arm], Xp)
            est_xl[arm] = xl_models[arm].effect(Xp).ravel()
        return lr_models, xl_models, est_lr, est_xl

    def build_scores(self, camp: DataFrame, tau: dict, est_xl: dict, est_lr: dict) -> DataFrame:
        """The scores file that notebook 04 (the optimizer) reads."""
        cfg = self.config
        offers = cfg.arms[1:]
        scores = camp[[cfg.id_col, "split", "churn_score"]].copy()
        scores["uplift_two_model_lr"] = tau["Two-Model LR"]
        scores["uplift_two_model_xgb"] = tau["Two-Model XGB"]
        scores["uplift_xlearner_single_offer"] = tau["X-Learner"]
        for arm, slug in zip(offers, cfg.slugs[1:]):
            scores[f"uplift_xlearner_{slug}"] = est_xl[arm]
            scores[f"uplift_lr_{slug}"] = est_lr[arm]
        E = np.column_stack([est_xl[arm] for arm in offers])           # estimated uplift per offer
        scores["best_offer"] = np.where(E.max(1) > 0, np.array(offers)[E.argmax(1)], "no offer")
        scores["best_offer_uplift"] = np.maximum(E.max(1), 0)
        scores["scored_in_sample"] = scores["split"] == "train"      # train-row scores are in-sample
        return scores

    # evaluation against the simulator truth (only possible because the data is simulated) 

    def evaluate(self, camp, truth, camp4, truth4, tau, est_xl, est_lr) -> dict:
        cfg = self.config
        top = cfg.uplift_params["eval_top_fraction"]
        top_name = f"true_uplift_top{int(top * 100)}"

        true_cate = truth["hidden_cate"].values
        methods = {**tau, "Churn-only": camp["churn_score"].values}
        result = {"single_offer": {}, "per_offer_held_out": {}}
        for split in ["validation", "test"]:
            mask = (camp["split"] == split).values
            k = int(top * mask.sum())
            result["single_offer"][split] = {}
            for name, v in methods.items():
                picked = np.argsort(-v[mask])[:k]
                result["single_offer"][split][name] = {
                    "spearman_vs_true": round(float(spearmanr(v[mask], true_cate[mask])[0]), 3),
                    top_name: round(float(true_cate[mask][picked].mean()), 3)}

        held_out = camp4["split"].isin(["validation", "test"]).values
        for arm, slug in zip(cfg.arms[1:], cfg.slugs[1:]):
            c = truth4[f"hidden_cate_{slug}"].values
            result["per_offer_held_out"][arm] = {
                name: round(float(spearmanr(v[held_out], c[held_out])[0]), 3)
                for name, v in [("Two-Model LR", est_lr[arm]), ("X-Learner", est_xl[arm])]}
        return result

    def check_parity(self, scores: DataFrame) -> dict:
        """Compares with notebook 03's customer_uplift_scores.csv (same seeds and settings, so it must match)."""
        cfg = self.config
        if not cfg.reference_scores_path.exists():
            self.steps_done.append("Notebook 03 scores file not found, parity check skipped")
            return {"checked": False}

        ref = read_csv(cfg.reference_scores_path)
        result = {"checked": True, "same_customer_order": ref[cfg.id_col].tolist() == scores[cfg.id_col].tolist()}
        if not result["same_customer_order"]:
            result["passed"] = False
            return result

        columns = [c for c in scores.columns if c.startswith("uplift_") or c in ("churn_score", "best_offer_uplift")]
        diffs = {c: float(np.abs(ref[c].values - scores[c].values).max()) for c in columns}
        worst = max(diffs, key=diffs.get)
        result.update(max_abs_diff=round(diffs[worst], 6), worst_column=worst,
                      best_offer_equal=bool((ref["best_offer"].values == scores["best_offer"].values).all()))
        result["passed"] = bool(diffs[worst] <= cfg.parity_atol and result["best_offer_equal"])
        return result

    # main method 

    def initiate_uplift_training(self) -> UpliftTrainerArtifact:
        try:
            cfg = self.config
            logger.info("Uplift training started")
            camp, truth, camp4, truth4 = self.load_data()
            is_train = (camp["split"] == "train").values
            is_val = (camp["split"] == "validation").values

            pre = self.build_preprocessor(camp, is_train)
            Xp = pre.transform(camp[cfg.features])
            self.shapes["X (encoded)"] = Xp.shape
            self.steps_done.append(f"Scaler + one-hot fitted on train rows only -> {Xp.shape[1]} encoded features")

            two_model, xlearner, tau = self.train_single_offer(Xp, camp, is_train)
            true_val = round(float(truth.loc[is_val, "hidden_cate"].mean()), 4)
            self.steps_done.append(
                "Single offer, trained on train rows: Two-Model LR, Two-Model XGB, EconML X-Learner. "
                "Mean estimated uplift on validation: "
                + ", ".join(f"{k} {v[is_val].mean():+.4f}" for k, v in tau.items())
                + f" (true mean {true_val:+.4f})")

            lr_models, xl_models, est_lr, est_xl = self.train_per_offer(Xp, camp4, is_train)
            self.steps_done.append("Four-arm campaign: per-offer Two-Model LR and X-Learner, each offer vs control")

            scores = self.build_scores(camp, tau, est_xl, est_lr)
            save_csv(scores, cfg.scores_path)
            self.shapes["uplift scores"] = scores.shape
            self.steps_done.append(f"Saved customer uplift scores; train rows are in-sample "
                                   f"(use validation/test only): {int(scores['scored_in_sample'].sum())} rows flagged")

            save_object({"preprocessor": pre, "features": cfg.features, "single_offer": two_model,
                         "multi_offer_lr": lr_models}, cfg.two_model_path)
            save_object({"preprocessor": pre, "features": cfg.features, "single_offer": xlearner,
                         "multi_offer": xl_models}, cfg.x_learner_path)
            bundle = load_object(cfg.x_learner_path)               # reload check, same as notebook 03
            is_test = (camp["split"] == "test").values
            reloaded = bundle["single_offer"].effect(bundle["preprocessor"].transform(camp.loc[is_test, cfg.features])).ravel()
            if not np.allclose(reloaded, tau["X-Learner"][is_test], atol=1e-4):
                raise UpliftTrainingError("Reloaded X-Learner gives different scores")

            save_json({"seed": cfg.seed, "features": cfg.features, "train_only_fit": True,
                       "uplift_params": cfg.uplift_params, "arms": cfg.arms,
                       "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                                    "econml": econml.__version__},
                       "data_source": "simulated",
                       "notes": ["synthetic data: results show the method recovers simulated effects, "
                                 "not real customer behaviour",
                                 "scores for train rows are in-sample",
                                 "no offer costs or margins included",
                                 "argmax over noisy offer estimates is optimistic (winner's curse)"]},
                      cfg.config_path)
            self.steps_done.append("Saved Two-Model and X-Learner bundles (reload check passed) and the config")

            evaluation = self.evaluate(camp, truth, camp4, truth4, tau, est_xl, est_lr)
            save_json(evaluation, cfg.eval_path)
            self.steps_done.append("Compared estimates with the simulator truth on validation and test (Spearman, top-20% true uplift)")

            parity = self.check_parity(scores)
            if parity["checked"]:
                self.steps_done.append(f"Parity check against notebook 03 scores: passed = {parity['passed']}")
                if not parity["passed"]:
                    raise ParityCheckError(f"Uplift scores differ from the notebook 03 file: {parity}")

            return UpliftTrainerArtifact(cfg.two_model_path, cfg.x_learner_path, cfg.config_path,
                                         cfg.scores_path, cfg.eval_path, self.shapes, evaluation, parity)
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, UpliftTrainingError, "Uplift training failed") from e


if __name__ == "__main__":
    trainer = UpliftTrainer()
    artifact = trainer.initiate_uplift_training()
    print_stage_summary("UPLIFT TRAINING", steps=trainer.steps_done, shapes=trainer.shapes)
    print("Single offer vs simulator truth:")
    for split, methods in artifact.evaluation["single_offer"].items():
        print(f"  {split}")
        for name, m in methods.items():
            print(f"    {name:<16} {m}")
    print("Per-offer Spearman (held-out):", artifact.evaluation["per_offer_held_out"])
    print("Parity:", artifact.parity)