import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.artifact import CampaignSimulationArtifact
from src.config import CampaignSimulationConfig, get_campaign_simulation_config
from src.exception import ChurnShieldError, ParityCheckError, SimulationError, wrap_error
from src.logger import get_logger
from src.utils import load_object, print_stage_summary, read_csv, save_csv, save_json

logger = get_logger(__name__)


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


class CampaignSimulation:
    def __init__(self, config: CampaignSimulationConfig = None):
        """
        Simulates the randomized retention campaigns of notebook 03 (single offer and four arms).
        The hidden truth is saved in separate files and never mixed into the observable data.
        """
        self.config = config or get_campaign_simulation_config()
        self.steps_done = []
        self.shapes = {}

    # step 1: customers and baseline churn score 

    def load_customers(self) -> DataFrame:
        parts = []
        for name, path in [("train", self.config.train_path), ("validation", self.config.val_path),
                           ("test", self.config.test_path)]:
            d = read_csv(path)
            d["split"] = name
            parts.append(d)
        base = pd.concat(parts, ignore_index=True)
        if not base[self.config.id_col].is_unique:
            raise SimulationError("customerID is not unique across the splits")
        if base[self.config.features].isnull().sum().sum() != 0:
            raise SimulationError("Missing values in the feature columns")
        self.steps_done.append(f"Loaded train/validation/test customers: {base.shape}, "
                               f"churn rate {base[self.config.target_col].mean():.4f}")
        return base

    def add_churn_score(self, base: DataFrame) -> DataFrame:
        """Train rows get out-of-fold scores (the pipeline was fitted on them); val/test use the pipeline directly."""
        pipe = load_object(self.config.churn_pipeline_path)
        features = self.config.features
        is_train = (base["split"] == "train").values
        cv = StratifiedKFold(5, shuffle=True, random_state=self.config.seed)

        score = np.zeros(len(base))
        score[is_train] = cross_val_predict(
            clone(pipe), base.loc[is_train, features], base.loc[is_train, self.config.target_col],
            cv=cv, method="predict_proba")[:, 1]
        score[~is_train] = pipe.predict_proba(base.loc[~is_train, features])[:, 1]
        base["churn_score"] = score
        self.steps_done.append("Added baseline churn_score: out-of-fold for train rows, direct for validation/test")
        return base

    # step 2: simulators 

    def customer_flags(self, df: DataFrame) -> dict:
        """The customer groups the simulator uses to decide who responds to an offer."""
        monthly = df["MonthlyCharges"]
        return {
            "zc": ((monthly - monthly.mean()) / monthly.std()).values,
            "fns": ((df["InternetService"] == "Fiber optic") & (df["TechSupport"] == "No")).values.astype(float),
            "new": (df["tenure"] <= 6).values.astype(float),
            "two": (df["Contract"] == "Two year").values.astype(float),
            "long": (df["tenure"] > 48).values.astype(float),
            "senior": (df["SeniorCitizen"] == "Yes").values.astype(float),
        }

    def simulate_single_offer(self, df: DataFrame):
        """Each customer is a Persuadable, Sure Thing, Lost Cause or Sleeping Dog; treatment is randomized 50/50."""
        p = self.config.sim_params
        rng = np.random.default_rng(self.config.seed)
        n = len(df)
        p_churn = df["churn_score"].values
        f = self.customer_flags(df)
        a, b = p["response"], p["harm"]

        r = sigmoid(a["b0"] + a["monthly_charges_z"] * f["zc"] + a["fiber_no_techsupport"] * f["fns"]
                    + a["tenure_le_6"] * f["new"])                    # share of would-be churners the offer saves
        d = sigmoid(b["b0"] + b["two_year"] * f["two"] + b["tenure_over_48"] * f["long"]
                    + b["senior"] * f["senior"])                      # share of would-be stayers the offer pushes away

        would_leave = rng.random(n) < p_churn
        u = rng.random(n)
        seg = np.where(would_leave, np.where(u < r, "Persuadable", "Lost Cause"),
                       np.where(u < d, "Sleeping Dog", "Sure Thing"))
        y0 = np.isin(seg, ["Sure Thing", "Sleeping Dog"]).astype(int)     # retained without the offer
        y1 = np.isin(seg, ["Sure Thing", "Persuadable"]).astype(int)      # retained with the offer
        t = rng.permutation(np.r_[np.ones(n // 2), np.zeros(n - n // 2)]).astype(int)

        obs = df[[self.config.id_col, "split"] + self.config.features].copy().reset_index(drop=True)
        obs["offer"] = np.where(t == 1, "retention_offer", "none")
        obs["treatment"] = t
        obs["retained"] = np.where(t == 1, y1, y0)
        obs["churn_score"] = p_churn

        truth = pd.DataFrame({
            self.config.id_col: df[self.config.id_col].values,
            "hidden_segment": seg, "hidden_y0": y0, "hidden_y1": y1,
            "hidden_tau": y1 - y0,
            "hidden_cate": p_churn * r - (1 - p_churn) * d,
        })
        return obs, truth

    def simulate_multi_arm(self, df: DataFrame):
        """Control + 10% discount + 20% discount + service upgrade, exactly balanced arms."""
        p = self.config.sim_params
        rng = np.random.default_rng(self.config.seed + p["multi_arm_seed_offset"])   # its own random stream
        n = len(df)
        prob = df["churn_score"].values
        f = self.customer_flags(df)
        h = p["harm"]
        harm = h["two_year"] * f["two"] + h["tenure_over_48"] * f["long"] + h["senior"] * f["senior"]

        leave = rng.random(n) < prob
        Y, C = [(~leave).astype(int)], []
        for slug in self.config.slugs[1:]:
            b0, bm, bf, bn = p["arms"][slug]["r"]
            r = sigmoid(b0 + bm * f["zc"] + bf * f["fns"] + bn * f["new"])
            d = sigmoid(p["arms"][slug]["d0"] + harm)
            u = rng.random(n)
            Y.append(np.where(leave, u < r, u >= d).astype(int))
            C.append(prob * r - (1 - prob) * d)
        t = rng.permutation(np.arange(n) % 4)

        obs = df[[self.config.id_col, "split"] + self.config.features].copy().reset_index(drop=True)
        obs["arm_id"] = t
        obs["arm"] = np.array(self.config.arms)[t]
        obs["retained"] = np.stack(Y)[t, np.arange(n)]
        obs["churn_score"] = prob

        truth = pd.DataFrame({
            self.config.id_col: df[self.config.id_col].values,
            **{f"hidden_y_{s}": Y[i] for i, s in enumerate(self.config.slugs)},
            **{f"hidden_cate_{s}": C[i] for i, s in enumerate(self.config.slugs[1:])},
        })
        return obs, truth

    # step 3: checks 

    def check_single_offer(self, camp: DataFrame, truth: DataFrame) -> dict:
        t = camp["treatment"]
        num_cols = camp[self.config.features].select_dtypes("number").columns.tolist() + ["churn_score"]
        smd = {c: (camp.loc[t == 1, c].mean() - camp.loc[t == 0, c].mean()) / camp[c].std() for c in num_cols}
        shares = truth["hidden_segment"].value_counts(normalize=True).round(3).to_dict()
        return {
            "treated": int(t.sum()), "control": int((1 - t).sum()),
            "observed_ate": round(float(camp.loc[t == 1, "retained"].mean() - camp.loc[t == 0, "retained"].mean()), 4),
            "true_mean_effect": round(float(truth["hidden_tau"].mean()), 4),
            "max_abs_smd": round(float(max(abs(v) for v in smd.values())), 3),
            "segment_shares": shares,
        }

    def check_multi_arm(self, camp: DataFrame) -> dict:
        control = camp.loc[camp["arm"] == self.config.arms[0], "retained"].mean()
        out = {}
        for arm in self.config.arms:
            g = camp[camp["arm"] == arm]
            out[arm] = {"n": len(g), "retention": round(float(g["retained"].mean()), 4),
                        "observed_ate": round(float(g["retained"].mean() - control), 4)}
        return out

    def check_parity(self, camp: DataFrame, camp_multi: DataFrame) -> dict:
        """Compares with the notebook 03 files. The simulation uses fixed seeds, so the draws must match exactly."""
        ref_path, ref_multi_path = self.config.reference_campaign_path, self.config.reference_multi_path
        if not (ref_path.exists() and ref_multi_path.exists()):
            self.steps_done.append("Notebook 03 files not found, parity check skipped")
            return {"checked": False}

        ref, ref_multi = read_csv(ref_path), read_csv(ref_multi_path)
        same_order = ref[self.config.id_col].tolist() == camp[self.config.id_col].tolist()
        result = {"checked": True, "same_customer_order": same_order}
        if same_order:
            result["treatment_equal"] = bool((ref["treatment"].values == camp["treatment"].values).all())
            result["retained_equal"] = bool((ref["retained"].values == camp["retained"].values).all())
            result["churn_score_max_abs_diff"] = round(float(np.abs(ref["churn_score"].values - camp["churn_score"].values).max()), 8)
            result["multi_arm_equal"] = bool((ref_multi["arm_id"].values == camp_multi["arm_id"].values).all()
                                            and (ref_multi["retained"].values == camp_multi["retained"].values).all())
        result["passed"] = bool(same_order and result.get("treatment_equal") and result.get("retained_equal")
                                and result.get("multi_arm_equal")
                                and result.get("churn_score_max_abs_diff", 1) <= self.config.parity_atol)
        return result

    # main method 

    def initiate_campaign_simulation(self) -> CampaignSimulationArtifact:
        try:
            logger.info("Campaign simulation started")
            base = self.add_churn_score(self.load_customers())

            camp, truth = self.simulate_single_offer(base)
            camp_multi, truth_multi = self.simulate_multi_arm(base)
            if any(c.startswith("hidden_") for c in list(camp.columns) + list(camp_multi.columns)):
                raise SimulationError("Hidden truth leaked into the observable data")
            self.steps_done.append("Simulated single-offer campaign (randomized 50/50) and four-arm campaign "
                                   "(exactly balanced); hidden truth kept in separate files")

            single = self.check_single_offer(camp, truth)
            arms = self.check_multi_arm(camp_multi)
            self.steps_done.append(
                f"Randomization checks: treated/control {single['treated']}/{single['control']}, "
                f"max |SMD| {single['max_abs_smd']}, observed ATE {single['observed_ate']:+.4f} "
                f"(true mean effect {single['true_mean_effect']:+.4f})")
            self.steps_done.append("Four-arm observed effects vs control: " + ", ".join(
                f"{a} {v['observed_ate']:+.4f}" for a, v in arms.items() if a != self.config.arms[0]))

            save_csv(camp, self.config.campaign_path)
            save_csv(truth, self.config.truth_path)
            save_csv(camp_multi, self.config.campaign_multi_path)
            save_csv(truth_multi, self.config.truth_multi_path)
            self.steps_done.append("Saved observable data and hidden-truth files (synthetic, data_source = simulated)")

            parity = self.check_parity(camp, camp_multi)
            save_json({"data_source": "simulated", "seed": self.config.seed, "single_offer": single,
                       "multi_arm": arms, "parity": parity,
                       "note": "synthetic data; results show the method recovers simulated effects, "
                               "not real customer behaviour"}, self.config.report_path)
            if parity["checked"]:
                self.steps_done.append(f"Parity check against notebook 03 files: passed = {parity['passed']}")
                if not parity["passed"]:
                    raise ParityCheckError(f"Simulation differs from the notebook 03 files: {parity}")

            self.shapes = {"campaign": camp.shape, "truth": truth.shape,
                           "campaign (multi-arm)": camp_multi.shape, "truth (multi-arm)": truth_multi.shape}
            return CampaignSimulationArtifact(self.config.campaign_path, self.config.truth_path,
                                              self.config.campaign_multi_path, self.config.truth_multi_path,
                                              self.config.report_path, self.shapes, parity)
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, SimulationError, "Campaign simulation failed") from e


if __name__ == "__main__":
    simulation = CampaignSimulation()
    artifact = simulation.initiate_campaign_simulation()
    print_stage_summary("CAMPAIGN SIMULATION", steps=simulation.steps_done, shapes=simulation.shapes)
    print("Parity:", artifact.parity)