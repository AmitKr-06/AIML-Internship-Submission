import numpy as np
import pandas as pd
import pandas
import pulp
import sklearn
from pandas import DataFrame

from src.artifact import OfferOptimizerArtifact
from src.config import OfferOptimizerConfig, get_offer_optimizer_config
from src.constants import DATA_SOURCE_SIMULATED
from src.exception import ChurnShieldError, OptimizationError, ParityCheckError, wrap_error
from src.logger import get_logger
from src.utils import print_stage_summary, read_csv, save_csv, save_json

logger = get_logger(__name__)


class OfferOptimizer:
    PARITY_REL_TOL = 1e-6                                              # relative difference in total net value
    CAPACITY_TEST = dict(budget=30_000, max_upgrades=100, min_contacts=150)   # same test as notebook 04

    def __init__(self, config: OfferOptimizerConfig = None):
        """
        Chooses the best offer per eligible customer to maximize expected net value under a fixed budget (PuLP / CBC).
        Works on validation + test customers only, because uplift scores of train rows are in-sample.
        Costs and CLV are ILLUSTRATIVE assumptions; the uplift effects come from the simulator.
        """
        self.config = config or get_offer_optimizer_config()
        self.steps_done = []
        self.shapes = {}
        self.cust_idx = None

    # step 1: customers 

    def load_customers(self) -> DataFrame:
        cfg = self.config
        scores, camp4, truth4 = read_csv(cfg.scores_path), read_csv(cfg.campaign_multi_path), read_csv(cfg.truth_multi_path)
        same_ids = (scores[cfg.id_col].values == camp4[cfg.id_col].values).all() \
            and (camp4[cfg.id_col].values == truth4[cfg.id_col].values).all()
        if not (same_ids and (scores["split"].values == camp4["split"].values).all()):
            raise OptimizationError("Scores, campaign and truth files do not have the same customers in the same order")

        full = camp4[[cfg.id_col, "split"] + cfg.features].copy()
        full["churn_score"] = scores["churn_score"].values
        for o in cfg.offers:
            full[f"uplift_xlearner_{o}"] = scores[f"uplift_xlearner_{o}"].values     # estimated offer-specific uplift
            full[f"uplift_lr_{o}"] = scores[f"uplift_lr_{o}"].values
            full[f"true_uplift_{o}"] = truth4[f"hidden_cate_{o}"].values              # simulator truth: evaluation ONLY

        held = full[full["split"].isin(["validation", "test"])].reset_index(drop=True)
        held["cust_id"] = np.arange(len(held))
        self.cust_idx = held.set_index("cust_id")
        self.shapes["all customers"] = full.shape
        self.shapes["held-out customers"] = held.shape
        self.steps_done.append(f"Loaded uplift scores and simulator truth; kept validation + test customers: {held.shape}")
        return held

    # step 2: value of each customer-offer pair 

    def clv_proxy(self, df: DataFrame):
        """Monthly gross margin x expected remaining months. ILLUSTRATIVE, not observed CLV. Offer cost is NOT included here."""
        p = self.config.opt_params
        monthly = df["MonthlyCharges"].to_numpy() * p["inr_per_unit"] * p["margin"]
        months = np.clip(p["horizon_months"] + p["tenure_months_slope"] * df["tenure"].to_numpy(),
                         p["horizon_months"], p["max_months"])
        return monthly * months

    def eligibility(self, df: DataFrame) -> dict:
        """Business rules: contract-locked (two-year) customers get no offer; the upgrade needs an internet service."""
        ok = {o: (df["Contract"] != "Two year").to_numpy() for o in self.config.offers}
        if "upg" in ok:
            ok["upg"] = ok["upg"] & (df["InternetService"] != "No").to_numpy()
        return ok

    def build_matrix(self, df: DataFrame) -> DataFrame:
        """One row per (customer, offer). exp_value = uplift x CLV; net_value = exp_value - offer cost."""
        cfg, p = self.config, self.config.opt_params
        clv, ok, parts = self.clv_proxy(df), self.eligibility(df), []
        for o in cfg.offers:
            x, l = df[f"uplift_xlearner_{o}"].to_numpy(), df[f"uplift_lr_{o}"].to_numpy()
            uplift = p["shrink"] * (x + l) / 2 - p["uplift_safety_margin"]       # shrinkage + safety margin (winner's-curse guard)
            parts.append(pd.DataFrame({
                "cust_id": df["cust_id"].values, cfg.id_col: df[cfg.id_col].values, "split": df["split"].values,
                "churn_score": df["churn_score"].values, "offer": o, "eligible": ok[o], "uplift": uplift,
                "true_uplift": df[f"true_uplift_{o}"].values, "clv": clv, "cost": float(cfg.offer_cost[o])}))
        M = pd.concat(parts, ignore_index=True)
        M["exp_value"] = M["uplift"] * M["clv"]
        M["net_value"] = M["exp_value"] - M["cost"]                       # what the optimizer sees
        M["true_exp_value"] = M["true_uplift"] * M["clv"]
        M["true_net"] = M["true_exp_value"] - M["cost"]                   # simulator truth, evaluation only
        if not M.groupby("cust_id").size().eq(len(cfg.offers)).all():
            raise OptimizationError("Every customer must have exactly one row per offer")
        self.shapes["customer-offer matrix"] = M.shape
        self.steps_done.append(
            f"Built the customer-offer matrix {M.shape}, {int(M['eligible'].sum())} eligible rows "
            f"(no two-year contracts; upgrade only with internet); uplift = {p['shrink']} x mean(X-Learner, Two-Model LR) "
            f"- {p['uplift_safety_margin']}")
        return M

    # step 3: the optimization problem 

    def optimize(self, M: DataFrame, budget: float, max_qty: dict = None, min_contacts: int = None,
                 max_contacts: int = None):
        """
        x_ij binary; maximize sum x_ij * net_ij  s.t.  sum x_ij * cost_j <= budget  and  sum_j x_ij <= 1 per customer.
        Only eligible pairs with positive expected net value become variables.
        """
        cand = M[M["eligible"] & (M["net_value"] > 0)]
        nv, cs = cand["net_value"].to_dict(), cand["cost"].to_dict()
        prob = pulp.LpProblem("offer_allocation", pulp.LpMaximize)
        x = {k: pulp.LpVariable(f"x_{k}", cat="Binary") for k in cand.index}

        prob += pulp.lpSum(nv[k] * x[k] for k in x)                              # objective
        prob += pulp.lpSum(cs[k] * x[k] for k in x) <= budget, "budget"          # budget constraint
        for cust, idx in cand.groupby("cust_id").groups.items():                 # one offer per customer
            if len(idx) > 1:
                prob += pulp.lpSum(x[k] for k in idx) <= 1, f"one_offer_{cust}"
        for offer, q in (max_qty or {}).items():                                 # optional capacity per offer
            keys = list(cand.index[cand["offer"] == offer])
            if keys:
                prob += pulp.lpSum(x[k] for k in keys) <= q, f"qty_{offer}"
        if min_contacts is not None:
            prob += pulp.lpSum(x.values()) >= min_contacts, "min_campaign"
        if max_contacts is not None:
            prob += pulp.lpSum(x.values()) <= max_contacts, "max_campaign"

        prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=self.config.opt_params["solver_time_limit"], gapRel=0))
        chosen = [k for k in x if x[k].value() is not None and x[k].value() > 0.5]
        return cand.loc[chosen].copy(), pulp.LpStatus[prob.status], (pulp.value(prob.objective) or 0.0)

    # step 4: checks and evaluation 

    def validate(self, A: DataFrame, budget: float, status: str, objective: float) -> dict:
        """Same constraint checks as notebook 04 Cell 10. Raises if any check fails."""
        c = self.cust_idx.loc[A["cust_id"]]
        checks = {
            "solver optimal": status == "Optimal",
            "budget not exceeded": bool(A["cost"].sum() <= budget + 1e-6),
            "one offer per customer": bool(A["cust_id"].is_unique),
            "all rows eligible": bool(A["eligible"].all()),
            "no two-year contracts": bool((c["Contract"] != "Two year").all()),
            "upgrade only with internet": bool(((A["offer"] != "upg").to_numpy()
                                                | (c["InternetService"] != "No").to_numpy()).all()),
            "no negative est. net value": bool((A["net_value"] > 0).all()),
            "objective = sum of net values": bool(abs(objective - A["net_value"].sum()) < 1e-3),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise OptimizationError(f"Allocation for budget {budget} failed checks: {failed}")
        return checks

    def evaluate(self, A: DataFrame, budget: float, status: str) -> dict:
        """est_net is what the optimizer saw; true_net uses the simulator's true uplift x assumed CLV."""
        cost = float(A["cost"].sum())
        result = {
            "status": status, "contacted": int(len(A)), "total_cost": cost,
            "utilization": round(cost / budget, 3),
            "est_net": round(float(A["net_value"].sum()), 3),
            "true_net": round(float(A["true_net"].sum()), 3),
            "incr_retained": round(float(A["true_uplift"].sum()), 3),
            "true_roi": round(float(A["true_net"].sum() / cost), 3) if cost else None,
            "pct_negative_true_uplift": round(float((A["true_uplift"] < 0).mean()), 3) if len(A) else None,
        }
        for o in self.config.offers:
            result[f"n_{o}"] = int((A["offer"] == o).sum())
        return result

    def check_capacity(self, M: DataFrame) -> dict:
        """Capacity and minimum-campaign constraints must be respected (same test as notebook 04 Cell 11)."""
        t = self.CAPACITY_TEST
        A, status, _ = self.optimize(M, t["budget"], max_qty={"upg": t["max_upgrades"]}, min_contacts=t["min_contacts"])
        upgrades = int((A["offer"] == "upg").sum())
        passed = status == "Optimal" and upgrades <= t["max_upgrades"] and len(A) >= t["min_contacts"]
        if not passed:
            raise OptimizationError(f"Capacity test failed: status {status}, upgrades {upgrades}, contacts {len(A)}")
        return {"status": status, "upgrades": upgrades, "contacts": int(len(A)), "passed": passed}

    def check_parity(self, assignments: DataFrame) -> dict:
        """Compares with notebook 04's optimized_assignments.csv (same data and settings, so totals must match)."""
        ref_path = self.config.reference_assignments_path
        if not ref_path.exists():
            self.steps_done.append("Notebook 04 assignments file not found, parity check skipped")
            return {"checked": False}

        ref = read_csv(ref_path)
        result = {"checked": True, "budgets": {}}
        passed = True
        for b in self.config.budgets:
            r, a = ref[ref["budget"] == b], assignments[assignments["budget"] == b]
            pairs_ref, pairs_new = set(zip(r["cust_id"], r["offer"])), set(zip(a["cust_id"], a["offer"]))
            rel_diff = abs(float(a["net_value"].sum()) - float(r["net_value"].sum())) / max(abs(float(r["net_value"].sum())), 1.0)
            ok = len(a) == len(r) and rel_diff <= self.PARITY_REL_TOL
            result["budgets"][str(b)] = {"contacted_new": int(len(a)), "contacted_notebook": int(len(r)),
                                        "net_value_rel_diff": round(rel_diff, 9),
                                        "pair_overlap": round(len(pairs_ref & pairs_new) / max(len(pairs_ref | pairs_new), 1), 4),
                                        "passed": ok}
            passed = passed and ok
        result["passed"] = passed
        return result

    # main method 

    def initiate_offer_optimization(self) -> OfferOptimizerArtifact:
        try:
            cfg = self.config
            logger.info("Offer optimization started")
            held = self.load_customers()
            M = self.build_matrix(held)

            runs, summary = {}, {}
            for budget in cfg.budgets:
                A, status, objective = self.optimize(M, budget)
                self.validate(A, budget, status, objective)
                summary[str(budget)] = self.evaluate(A, budget, status)
                runs[budget] = A
            self.steps_done.append(
                f"Solved the allocation for budgets {cfg.budgets} with PuLP/CBC; every run passed the 8 constraint checks")

            capacity = self.check_capacity(M)
            self.steps_done.append(
                f"Capacity test (max {self.CAPACITY_TEST['max_upgrades']} upgrades, min {self.CAPACITY_TEST['min_contacts']} contacts): "
                f"{capacity['upgrades']} upgrades, {capacity['contacts']} contacts")

            acols = ["budget", "cust_id", cfg.id_col, "split", "offer", "cost", "uplift", "clv", "exp_value", "net_value", "churn_score"]
            assignments = pd.concat([A.assign(budget=b) for b, A in runs.items()])[acols].copy()
            assignments["offer_name"] = assignments["offer"].map(cfg.offer_name)
            assignments["data_source"] = DATA_SOURCE_SIMULATED          # uplift effects are simulated, costs are illustrative
            self.shapes["assignments"] = assignments.shape

            save_csv(M.round(4), cfg.matrix_path)
            save_csv(assignments.round(4), cfg.assignments_path)
            parity = self.check_parity(assignments)
            save_json({"data_source": DATA_SOURCE_SIMULATED,
                       "note": "costs and CLV are illustrative assumptions; uplift effects are simulated; "
                               "true_net = simulator uplift x assumed CLV - illustrative cost",
                       "budgets": summary, "capacity_test": capacity, "parity": parity}, cfg.summary_path)
            save_json({"seed": cfg.seed, "offers": cfg.offers, "offer_names": cfg.offer_name,
                       "illustrative_cost_Rs": cfg.offer_cost, "budgets": cfg.budgets, "params": cfg.opt_params,
                       "uplift_input": "mean(X-Learner, Two-Model LR), shrunk and reduced by a safety margin",
                       "eligibility": "no two-year contracts; service upgrade only with internet service",
                       "solver": {"library": "PuLP " + pulp.__version__, "backend": "CBC", "gapRel": 0},
                       "population": "validation + test customers only (train-row scores are in-sample)",
                       "versions": {"pulp": pulp.__version__, "pandas": pandas.__version__, "sklearn": sklearn.__version__},
                       "notes": ["synthetic data: results show the optimizer works on simulated effects, not real customer behaviour",
                                 "costs and CLV are illustrative assumptions",
                                 "argmax over noisy offer estimates is optimistic; shrinkage and margin are applied before choosing offers"]},
                      cfg.config_path)
            self.steps_done.append("Saved the matrix, assignments, summary and optimizer config")

            if parity["checked"]:
                self.steps_done.append(f"Parity check against notebook 04 assignments: passed = {parity['passed']}")
                if not parity["passed"]:
                    raise ParityCheckError(f"Assignments differ from the notebook 04 file: {parity}")

            return OfferOptimizerArtifact(cfg.matrix_path, cfg.assignments_path, cfg.summary_path,
                                          cfg.config_path, self.shapes, summary, parity)
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, OptimizationError, "Offer optimization failed") from e


if __name__ == "__main__":
    optimizer = OfferOptimizer()
    artifact = optimizer.initiate_offer_optimization()
    print_stage_summary("OFFER OPTIMIZATION", steps=optimizer.steps_done, shapes=optimizer.shapes)
    print("Results by budget (est_net = optimizer's view, true_net = simulator truth x assumed CLV):")
    for budget, r in artifact.results.items():
        print(f"  Rs {int(budget):>6,} | contacted {r['contacted']:>4} | "
              f"d10 {r['n_d10']:>3} d20 {r['n_d20']:>3} upg {r['n_upg']:>3} | est_net {r['est_net']:>12,.0f} | "
              f"true_net {r['true_net']:>12,.0f} | incr_retained {r['incr_retained']:>7.1f} | true_roi {r['true_roi']}")
    print("Parity:", artifact.parity)