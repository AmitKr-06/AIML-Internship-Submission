import json

import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy.stats import chi2_contingency, fisher_exact, norm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.artifact import ExperimentArtifact
from src.components.offer_optimizer import OfferOptimizer
from src.config import ExperimentConfig, get_experiment_config
from src.constants import DATA_SOURCE_SIMULATED
from src.exception import ChurnShieldError, ExperimentError, ParityCheckError, wrap_error
from src.logger import get_logger
from src.utils import print_stage_summary, read_csv, save_csv, save_json

logger = get_logger(__name__)

STRATEGY_NAMES = ["Random", "Churn-only", "Uplift-based", "Optimized (PuLP)", "Churn ranking + best offer (extra)"]


# Statistics helpers (notebook 05)

def lift_tests(yT, yC, rng, B=2000, boot=True) -> dict:
    """Retention lift of treatment vs control: z-test, chi-square, Fisher exact, Wald CI and bootstrap CI."""
    nT, nC, xT, xC = len(yT), len(yC), yT.sum(), yC.sum()
    rT, rC = xT / nT, xC / nC
    d = rT - rC
    pp = (xT + xC) / (nT + nC)
    se0 = np.sqrt(pp * (1 - pp) * (1 / nT + 1 / nC))                    # pooled standard error
    se1 = np.sqrt(rT * (1 - rT) / nT + rC * (1 - rC) / nC)              # unpooled standard error
    z = d / se0 if se0 > 0 else np.nan
    out = {"n_T": nT, "n_C": nC, "ret_T": rT, "ret_C": rC, "abs_lift": d,
           "rel_lift_pct": 100 * d / rC if rC > 0 else np.nan,
           "z": z, "p_z": 2 * norm.sf(abs(z)) if se0 > 0 else np.nan,   # two-proportion z-test (pooled)
           "ci_lo": d - 1.96 * se1, "ci_hi": d + 1.96 * se1}            # Wald 95% CI for the absolute lift
    tab = np.array([[xT, nT - xT], [xC, nC - xC]])
    out["p_chi2"] = chi2_contingency(tab, correction=False)[1] if (tab.sum(0) > 0).all() and (tab.sum(1) > 0).all() else np.nan
    out["p_fisher"] = fisher_exact(tab)[1]                              # exact test: safe for small groups
    if boot:
        iT, iC = rng.integers(0, nT, (B, nT)), rng.integers(0, nC, (B, nC))
        mT, mC = yT[iT].mean(1), yC[iC].mean(1)
        bd = mT - mC
        rel = 100 * bd / np.where(mC > 0, mC, np.nan)
        out.update(boot_lo=np.percentile(bd, 2.5), boot_hi=np.percentile(bd, 97.5),
                   boot_rel_lo=np.nanpercentile(rel, 2.5), boot_rel_hi=np.nanpercentile(rel, 97.5))
    return out


def holm(p):
    """Holm adjustment (controls the family-wise error rate)."""
    p = np.asarray(p, float)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bh(p):
    """Benjamini-Hochberg adjustment (controls the false discovery rate)."""
    p = np.asarray(p, float)
    m = len(p)
    adj = np.empty(m)
    run = 1.0
    for rank, i in zip(range(m, 0, -1), np.argsort(p)[::-1]):
        run = min(run, p[i] * m / rank)
        adj[i] = run
    return adj


class ExperimentAnalysis:
    def __init__(self, config: ExperimentConfig = None):
        """
        Notebook 05: the randomized pilot and the strategy A/B tests (50/50 holdout inside each targeted list),
        with lift, significance, multiple-comparison correction, incremental profit and repeated-experiment checks.
        Outcomes come from the simulator's stored potential outcomes, so everything here is SIMULATED.
        """
        self.config = config or get_experiment_config()
        self.optimizer = OfferOptimizer()               # reuse the solver and the CLV proxy from the optimizer stage
        self.steps_done = []
        self.shapes = {}
        self.slug_index = {s: i for i, s in enumerate(self.config.slugs)}      # control=0, d10=1, d20=2, upg=3
        self.margin = self.config.opt_params["margin"]
        self.B = self.config.exp_params["bootstrap_resamples"]
        self.primary = self.config.exp_params["primary_budget"]

    # step 1: load data 

    def load_data(self) -> None:
        cfg = self.config
        camp4, truth4, M = read_csv(cfg.campaign_multi_path), read_csv(cfg.truth_multi_path), read_csv(cfg.matrix_path)
        if not (camp4["customerID"].values == truth4["customerID"].values).all():
            raise ExperimentError("Campaign and truth files have different customer order")

        # potential outcomes under every arm; the observed outcome must equal the outcome of the assigned arm
        Y_all = truth4[[f"hidden_y_{s}" for s in cfg.slugs]].to_numpy()
        if not (camp4["retained"].values == Y_all[np.arange(len(camp4)), camp4["arm_id"].values]).all():
            raise ExperimentError("Observed outcomes differ from the assigned arm's potential outcome")

        # held-out customers (validation + test) = the population the optimizer worked on
        held_pos = np.where(camp4["split"].isin(["validation", "test"]))[0]
        cid_tab = M.drop_duplicates("cust_id").sort_values("cust_id")
        if not (len(cid_tab) == len(held_pos) and (cid_tab["customerID"].values == camp4["customerID"].values[held_pos]).all()):
            raise ExperimentError("Optimizer matrix and campaign file do not describe the same held-out customers")

        H = camp4.iloc[held_pos].reset_index(drop=True)
        H["cust_id"] = np.arange(len(H))
        V_all = self.optimizer.clv_proxy(camp4)                      # value (gross margin, Rs) of keeping each customer
        V_h = V_all[held_pos]
        if not np.allclose(V_h, cid_tab["clv"].values, atol=0.01):
            raise ExperimentError("CLV proxy differs from the optimizer stage")

        self.camp4, self.truth4, self.M, self.Y_all, self.Y_h, self.H, self.V_all, self.V_h = \
            camp4, truth4, M, Y_all, Y_all[held_pos], H, V_all, V_h
        self.shapes["pilot customers"] = camp4.shape
        self.shapes["held-out customers"] = H.shape
        self.steps_done.append(f"Loaded the pilot ({camp4.shape[0]} customers, 4 arms), the hidden potential outcomes and the "
                               f"optimizer matrix; {len(H)} held-out customers; CLV proxy matches the optimizer stage")

    # step 2: pilot 

    def check_pilot_randomization(self) -> dict:
        """Standardized mean differences vs control, categorical balance, and can the features predict the arm?"""
        cfg, camp4 = self.config, self.camp4
        num_f = camp4[cfg.features].select_dtypes("number").columns.tolist() + ["churn_score"]
        cat_f = camp4[cfg.features].select_dtypes(exclude="number").columns.tolist()
        ctrl = camp4["arm_id"] == 0
        max_smd = max(abs((camp4.loc[camp4["arm_id"] == k, c].mean() - camp4.loc[ctrl, c].mean()) / camp4[c].std())
                      for k in range(1, len(cfg.slugs)) for c in num_f)
        p_values = pd.Series({c: chi2_contingency(pd.crosstab(camp4[c], camp4["arm_id"]))[1] for c in cat_f})

        pre = ColumnTransformer([("n", StandardScaler(), camp4[cfg.features].select_dtypes("number").columns.tolist()),
                                 ("c", OneHotEncoder(handle_unknown="ignore"), cat_f)])
        aucs = {}
        for k, slug in enumerate(cfg.slugs[1:], start=1):
            sel = camp4["arm_id"].isin([0, k]).values
            auc = cross_val_score(Pipeline([("pre", pre), ("m", LogisticRegression(max_iter=1000))]),
                                  camp4.loc[sel, cfg.features], (camp4.loc[sel, "arm_id"] == k).astype(int),
                                  cv=StratifiedKFold(5, shuffle=True, random_state=cfg.seed), scoring="roc_auc").mean()
            aucs[cfg.offer_name[slug]] = round(float(auc), 3)
        result = {"max_abs_smd": round(float(max_smd), 3), "categorical_p_below_0.05": int((p_values < 0.05).sum()),
                  "categorical_tests": len(p_values), "arm_prediction_auc": aucs}
        self.steps_done.append(f"Pilot randomization checks: max |SMD| {result['max_abs_smd']}, "
                               f"{result['categorical_p_below_0.05']} of {result['categorical_tests']} categorical p-values below 0.05, "
                               f"feature AUC for the arm {list(aucs.values())} (0.5 = random)")
        return result

    def run_pilot(self):
        """Each offer vs control on all customers (notebook 05 Cell 5), plus the simulator's true effect."""
        cfg, camp4 = self.config, self.camp4
        rng = np.random.default_rng(cfg.seed + cfg.exp_params["seed_offsets"]["pilot"])
        yc = camp4.loc[camp4["arm_id"] == 0, "retained"].to_numpy()
        rows = []
        for k, slug in enumerate(cfg.slugs[1:], start=1):
            yt = camp4.loc[camp4["arm_id"] == k, "retained"].to_numpy()
            rows.append({"comparison": f"{cfg.offer_name[slug]} vs control", "offer": slug,
                         **lift_tests(yt, yc, rng, self.B)})
        pilot = pd.DataFrame(rows)
        true_effect = {cfg.offer_name[s]: round(float((self.truth4[f"hidden_y_{s}"] - self.truth4["hidden_y_control"]).mean()), 4)
                       for s in cfg.slugs[1:]}
        self.steps_done.append("Pilot lift, offer vs control: " + ", ".join(
            f"{r.offer} {r.abs_lift:+.4f} (p={r.p_z:.4f})" for r in pilot.itertuples())
            + " | simulation truth: " + ", ".join(f"{v:+.4f}" for v in true_effect.values()))
        return pilot, true_effect

    def run_multiple_comparisons(self) -> DataFrame:
        """Three families of tests with Holm and Benjamini-Hochberg correction (notebook 05 Cell 13)."""
        cfg, camp4 = self.config, self.camp4
        rng = np.random.default_rng(0)                      # not used: boot=False
        slugs, name = cfg.slugs, cfg.offer_name
        arm, y_obs = camp4["arm_id"].to_numpy(), camp4["retained"].to_numpy()
        fns = ((camp4["InternetService"] == "Fiber optic") & (camp4["TechSupport"] == "No")).to_numpy()   # group the simulator makes responsive

        def arm_y(k, mask=None):
            return y_obs[(arm == k) if mask is None else (arm == k) & mask]

        fam = []
        for k, s in enumerate(slugs[1:], 1):
            fam.append({"family": "1: offer vs control (all customers)", "comparison": f"{name[s]} vs control",
                        **lift_tests(arm_y(k), arm_y(0), rng, boot=False)})
        for a, b in [(3, 2), (3, 1), (2, 1)]:
            fam.append({"family": "2: offer vs offer (all customers)", "comparison": f"{name[slugs[a]]} vs {name[slugs[b]]}",
                        **lift_tests(arm_y(a), arm_y(b), rng, boot=False)})
        for gname, gm in [("fiber, no tech support", fns), ("everyone else", ~fns)]:
            for k, s in enumerate(slugs[1:], 1):
                fam.append({"family": "3: offer vs control by customer group", "comparison": f"{name[s]} vs control | {gname}",
                            **lift_tests(arm_y(k, gm), arm_y(0, gm), rng, boot=False)})
        mc = pd.DataFrame(fam)
        mc["p_holm"] = mc.groupby("family")["p_z"].transform(lambda s: pd.Series(holm(s.values), index=s.index))
        mc["p_bh"] = mc.groupby("family")["p_z"].transform(lambda s: pd.Series(bh(s.values), index=s.index))
        mc["sig_raw"], mc["sig_holm"] = mc["p_z"] < 0.05, mc["p_holm"] < 0.05

        self.fns, self.arm, self.y_obs = fns, arm, y_obs
        self.steps_done.append(f"Multiple-comparison tables: {len(mc)} pilot tests (offer vs control, offer vs offer, by customer group) "
                               f"with Holm and Benjamini-Hochberg; {int(mc['sig_holm'].sum())} significant after Holm")
        return mc

    def run_offer_economics(self) -> DataFrame:
        """Observed margin lift minus offer cost, per customer treated (notebook 05 Cell 13, second part)."""
        cfg = self.config
        w = self.y_obs * self.V_all
        rows = []
        for gname, gm in [("all customers", np.ones(len(self.camp4), bool)), ("fiber, no tech support", self.fns), ("everyone else", ~self.fns)]:
            wc = w[(self.arm == 0) & gm]
            for k, s in enumerate(cfg.slugs[1:], 1):
                wt = w[(self.arm == k) & gm]
                ml = wt.mean() - wc.mean()
                se = np.sqrt(wt.var(ddof=1) / len(wt) + wc.var(ddof=1) / len(wc))
                true_ml = ((self.Y_all[:, k] - self.Y_all[:, 0]) * self.V_all)[gm].mean()
                cost = float(cfg.offer_cost[s]) if hasattr(cfg, "offer_cost") else float(self.M.loc[self.M["offer"] == s, "cost"].iloc[0])
                rows.append({"group": gname, "offer": cfg.offer_name[s], "n_T": len(wt), "n_C": len(wc),
                             "margin_lift_per_customer": ml, "cost": cost, "profit_per_customer": ml - cost,
                             "profit_lo": ml - 1.96 * se - cost, "profit_hi": ml + 1.96 * se - cost,
                             "roi": (ml - cost) / cost, "true_profit_per_customer": true_ml - cost})
        return pd.DataFrame(rows)

    def run_heterogeneity(self) -> DataFrame:
        """Does the offer effect differ between fiber-without-tech-support customers and everyone else? (Cell 18, exploratory)"""
        cfg = self.config
        rng = np.random.default_rng(0)                      # not used: boot=False
        rows = []
        for k, s in enumerate(cfg.slugs[1:], 1):
            a = lift_tests(self.y_obs[(self.arm == k) & self.fns], self.y_obs[(self.arm == 0) & self.fns], rng, boot=False)
            c_ = lift_tests(self.y_obs[(self.arm == k) & ~self.fns], self.y_obs[(self.arm == 0) & ~self.fns], rng, boot=False)
            se_a, se_c = (a["ci_hi"] - a["ci_lo"]) / 3.92, (c_["ci_hi"] - c_["ci_lo"]) / 3.92
            d = a["abs_lift"] - c_["abs_lift"]
            se = np.sqrt(se_a ** 2 + se_c ** 2)
            z = d / se
            rows.append({"offer": cfg.offer_name[s], "lift_fiber_no_support": a["abs_lift"], "lift_others": c_["abs_lift"],
                         "difference": d, "ci_lo": d - 1.96 * se, "ci_hi": d + 1.96 * se, "z": z, "p": 2 * norm.sf(abs(z))})
        het = pd.DataFrame(rows)
        het["p_holm"] = holm(het["p"].values)
        self.steps_done.append("Heterogeneity test (fiber, no tech support vs others), Holm p: " + ", ".join(
            f"{r.offer} {r.p_holm:.4f}" for r in het.itertuples()))
        return het

    # step 3: strategies (costs and eligibility as the optimizer stage) 

    @staticmethod
    def fill_budget(d: DataFrame, budget: float) -> DataFrame:
        """Walks down a priority list and keeps a row while the budget allows."""
        spent, keep = 0.0, []
        for k, c in zip(d.index, d["cost"].to_numpy()):
            if spent + c <= budget:
                keep.append(k)
                spent += c
        return d.loc[keep]

    def select_customers(self, name: str, budget: float) -> DataFrame:
        M = self.M
        if name == "Random":
            return self.fill_budget(M[M["eligible"]].sample(frac=1, random_state=self.config.seed).drop_duplicates("cust_id"), budget)
        if name == "Churn-only":
            d = M[M["eligible"] & (M["offer"] == self.config.default_offer)]
            return self.fill_budget(d.sort_values("churn_score", ascending=False, kind="stable"), budget)
        if name == "Uplift-based":
            d = M[M["eligible"]]
            d = d.loc[d.groupby("cust_id")["uplift"].idxmax()]
            return self.fill_budget(d[d["uplift"] > 0].sort_values("uplift", ascending=False, kind="stable"), budget)
        if name == "Optimized (PuLP)":
            return self.optimizer.optimize(M, budget)[0]
        if name == "Churn ranking + best offer (extra)":
            d = M[M["eligible"]]
            d = d.loc[d.groupby("cust_id")["uplift"].idxmax()]
            return self.fill_budget(d.sort_values("churn_score", ascending=False, kind="stable"), budget)
        raise ExperimentError(f"Unknown strategy: {name}")

    def check_optimizer_reproduces(self) -> None:
        """The PuLP strategy must reproduce the saved optimizer assignments (notebook 05 Cell 7)."""
        saved = read_csv(self.config.assignments_path)
        for b in self.config.budgets:
            A, s = self.optimizer.optimize(self.M, b)[0], saved[saved["budget"] == b]
            if abs(A["net_value"].sum() - s["net_value"].sum()) / s["net_value"].sum() >= 1e-3:
                raise ExperimentError(f"PuLP no longer reproduces the optimizer stage at budget {b}")
        self.steps_done.append("PuLP strategy reproduces the saved optimizer assignments at every budget")

    # step 4: the experiment engine (notebook 05) 

    @staticmethod
    def randomize(A: DataFrame, rng) -> np.ndarray:
        """50/50 within each planned-offer stratum (treatment = planned offer, control = holdout)."""
        treat, offs = np.zeros(len(A), bool), A["offer"].to_numpy()
        for o in np.unique(offs):
            idx = rng.permutation(np.where(offs == o)[0])
            k = len(idx) // 2 + int((len(idx) % 2) * (rng.random() < 0.5))
            treat[idx[:k]] = True
        return treat

    def observe(self, A: DataFrame, treat: np.ndarray) -> np.ndarray:
        """Outcome read from the stored potential outcomes: planned offer if treated, control otherwise."""
        cid, oi = A["cust_id"].to_numpy(), A["offer"].map(self.slug_index).to_numpy()
        return np.where(treat, self.Y_h[cid, oi], self.Y_h[cid, 0])

    def analyze(self, A: DataFrame, treat: np.ndarray, y: np.ndarray, rng) -> dict:
        """Lift, tests and business impact from OBSERVED data only."""
        cid, c = A["cust_id"].to_numpy(), A["cost"].to_numpy()
        v = self.V_h[cid]
        yT, yC = y[treat], y[~treat]
        r = lift_tests(yT, yC, rng, self.B)
        wT, wC = yT * v[treat], yC * v[~treat]
        m_lift = wT.mean() - wC.mean()                       # observed gross-margin lift per treated customer (Rs)
        n_sel, nT = len(A), int(treat.sum())
        r.update(n_selected=n_sel, cost_experiment=c[treat].sum(), cost_rollout=c.sum(),
                 est_inc_retained_exp=r["abs_lift"] * nT, est_inc_retained=r["abs_lift"] * n_sel,
                 est_inc_margin=m_lift * n_sel, est_inc_revenue=m_lift * n_sel / self.margin)
        r["est_profit"] = r["est_inc_margin"] - r["cost_rollout"]
        r["est_roi"] = r["est_profit"] / r["cost_rollout"]
        bm = wT[rng.integers(0, nT, (self.B, nT))].mean(1) - wC[rng.integers(0, len(wC), (self.B, len(wC)))].mean(1)
        r["profit_lo"], r["profit_hi"] = np.percentile(bm, [2.5, 97.5]) * n_sel - r["cost_rollout"]   # bootstrap CI for incremental profit
        return r

    def truth_metrics(self, A: DataFrame) -> dict:
        """Simulation truth for the FULL rollout of the same list."""
        cid, oi = A["cust_id"].to_numpy(), A["offer"].map(self.slug_index).to_numpy()
        v = self.V_h[cid]
        tau = self.Y_h[cid, oi] - self.Y_h[cid, 0]            # realized individual effect in {-1, 0, +1}
        return {"true_exp_lift": A["true_uplift"].mean(), "true_exp_inc_retained": A["true_uplift"].sum(),
                "true_exp_profit": A["true_net"].sum(),
                "real_lift": tau.mean(), "real_inc_retained": tau.sum(),
                "real_inc_margin": (tau * v).sum(), "real_profit": (tau * v).sum() - A["cost"].sum()}

    def balance(self, A: DataFrame, treat: np.ndarray) -> dict:
        """Standardized mean difference, treatment minus control."""
        d = self.H.loc[A["cust_id"].to_numpy()].reset_index(drop=True).assign(clv=self.V_h[A["cust_id"].to_numpy()])
        d["fiber_no_support"] = ((d["InternetService"] == "Fiber optic") & (d["TechSupport"] == "No")).astype(float)
        d["month_to_month"] = (d["Contract"] == "Month-to-month").astype(float)
        cols = ["churn_score", "clv", "tenure", "MonthlyCharges", "fiber_no_support", "month_to_month"]
        return ((d.loc[treat, cols].mean() - d.loc[~treat, cols].mean()) / d[cols].std().replace(0, np.nan)).to_dict()

    def run_strategy_experiments(self):
        """One randomized experiment per strategy and budget (what an analyst would see)."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed + cfg.exp_params["seed_offsets"]["strategies"])
        sel_cache, ab_rows, bal_rows, cust_rows = {}, [], [], []
        for b in cfg.budgets:
            for name in STRATEGY_NAMES:
                A = self.select_customers(name, b).copy()
                sel_cache[(name, b)] = A
                treat = self.randomize(A, rng)
                y = self.observe(A, treat)
                r = self.analyze(A, treat, y, rng)
                r.update(strategy=name, budget=b, **self.truth_metrics(A))
                ab_rows.append(r)
                bal_rows.append({"strategy": name, "budget": b, **self.balance(A, treat)})
                cust_rows.append(A[["customerID", "cust_id", "offer", "cost", "clv", "churn_score", "uplift"]]
                                 .assign(strategy=name, budget=b, treated=treat.astype(int), retained=y))
        ab, bal = pd.DataFrame(ab_rows), pd.DataFrame(bal_rows)
        participants = pd.concat(cust_rows, ignore_index=True)
        max_smd = float(bal.drop(columns=["strategy", "budget"]).abs().max().max())
        self.steps_done.append(f"Ran {len(ab)} strategy A/B experiments ({len(STRATEGY_NAMES)} strategies x {len(cfg.budgets)} budgets), "
                               f"{len(participants)} participant records; max |SMD| between treatment and holdout {max_smd:.2f} (small lists are noisy)")
        return ab, bal, participants, sel_cache

    def run_repeated_experiments(self, sel_cache: dict) -> DataFrame:
        """Repeat each randomization R times: power, bias, CI coverage and how often the profit estimate is positive (Cell 11)."""
        cfg = self.config
        R = cfg.exp_params["replications"]
        rng = np.random.default_rng(cfg.seed + cfg.exp_params["seed_offsets"]["repeats"])
        rows = []
        for (name, b), A in sel_cache.items():
            cid, oi = A["cust_id"].to_numpy(), A["offer"].map(self.slug_index).to_numpy()
            v, c, n = self.V_h[cid], A["cost"].to_numpy(), len(A)
            yO, yC0 = self.Y_h[cid, oi], self.Y_h[cid, 0]
            tau = yO - yC0
            target_lift, target_profit = tau.mean(), (tau * v).sum() - c.sum()     # finite-sample truth for this list
            out = []
            for _ in range(R):
                treat = self.randomize(A, rng)
                yT, yC = yO[treat], yC0[~treat]
                nT, nC = len(yT), len(yC)
                d = yT.mean() - yC.mean()
                pp = (yT.sum() + yC.sum()) / (nT + nC)
                se0 = np.sqrt(pp * (1 - pp) * (1 / nT + 1 / nC))
                se1 = np.sqrt(yT.var() / nT + yC.var() / nC)
                z = d / se0 if se0 > 0 else 0.0
                m = (yT * v[treat]).mean() - (yC * v[~treat]).mean()
                out.append((d, 2 * norm.sf(abs(z)), d - 1.96 * se1 <= target_lift <= d + 1.96 * se1, m * n - c.sum()))
            o = np.array(out, dtype=float)
            rows.append({"strategy": name, "budget": b, "n_selected": n, "target_lift": target_lift,
                         "mean_est_lift": o[:, 0].mean(), "sd_est_lift": o[:, 0].std(),
                         "power": (o[:, 1] < 0.05).mean(), "ci_coverage": o[:, 2].mean(), "target_profit": target_profit,
                         "mean_est_profit": o[:, 3].mean(), "sd_est_profit": o[:, 3].std(),
                         "share_profit_positive": (o[:, 3] > 0).mean()})
        reps = pd.DataFrame(rows)
        self.steps_done.append(f"Repeated each randomization {R} times: power, CI coverage "
                               f"{reps['ci_coverage'].min():.3f}-{reps['ci_coverage'].max():.3f}, profit estimates vs target")
        return reps

    # step 5: result tables (same as the notebook files) 

    def build_tables(self, pilot, mc, offer_econ, het, ab, reps) -> dict:
        holm_bh = ab.copy()
        holm_bh["p_holm"], holm_bh["p_bh"] = np.nan, np.nan
        m_ = holm_bh["budget"] == self.primary          # correction across the strategies at the primary budget
        holm_bh.loc[m_, "p_holm"], holm_bh.loc[m_, "p_bh"] = holm(holm_bh.loc[m_, "p_z"].values), bh(holm_bh.loc[m_, "p_z"].values)
        holm_bh["comparison"] = holm_bh["strategy"] + " @ Rs " + holm_bh["budget"].map("{:,}".format)

        summ = ab.merge(reps[["strategy", "budget", "power", "ci_coverage", "share_profit_positive",
                              "mean_est_profit", "sd_est_profit"]], on=["strategy", "budget"])

        lift_cols = ["n_T", "n_C", "ret_T", "ret_C", "abs_lift", "rel_lift_pct", "ci_lo", "ci_hi",
                     "boot_lo", "boot_hi", "boot_rel_lo", "boot_rel_hi"]
        rl = pd.concat([pilot.assign(experiment="pilot (all customers, randomized arms)")[["experiment", "comparison"] + lift_cols],
                        holm_bh.assign(experiment="strategy A/B (holdout within targeted list)")[["experiment", "comparison"] + lift_cols]])

        tcols = ["experiment", "family", "comparison", "abs_lift", "ci_lo", "ci_hi", "z", "p_z", "p_chi2", "p_fisher", "p_holm", "p_bh"]
        st = pd.concat([mc.assign(experiment="pilot")[tcols],
                        holm_bh.assign(experiment="strategy A/B",
                                       family="strategy vs its own holdout (Holm/BH across strategies at the primary budget)")[tcols]])

        rev = ab[["strategy", "budget", "n_selected", "est_inc_retained", "est_inc_revenue", "est_inc_margin", "cost_rollout",
                  "est_profit", "true_exp_inc_retained", "true_exp_profit", "real_inc_retained", "real_inc_margin", "real_profit"]].copy()
        rev["value_per_incremental_retained"] = rev["est_inc_margin"] / rev["est_inc_retained"].where(rev["est_inc_retained"] > 0)

        roi = ab[["strategy", "budget", "cost_rollout", "est_profit", "profit_lo", "profit_hi", "est_roi"]].copy()
        roi["true_exp_roi"], roi["real_roi"] = ab["true_exp_profit"] / ab["cost_rollout"], ab["real_profit"] / ab["cost_rollout"]

        return {"ab_test_summary": (summ, 4), "retention_lift": (rl, 4), "statistical_test_results": (st, 5),
                "incremental_revenue": (rev, 2), "campaign_roi": (roi, 3), "offer_economics": (offer_econ, 3),
                "heterogeneity_tests": (het, 5)}

    # step 6: parity with the notebook 05 files 

    def check_parity(self, summ: DataFrame, participants: DataFrame) -> dict:
        cfg = self.config
        if not (cfg.reference_summary_path.exists() and cfg.reference_participants_path.exists()):
            self.steps_done.append("Notebook 05 files not found, parity check skipped")
            return {"checked": False}

        ref = read_csv(cfg.reference_summary_path)
        cols = ["n_selected", "abs_lift", "p_z", "est_inc_retained", "est_profit", "profit_lo", "profit_hi",
                "real_profit", "power", "ci_coverage"]
        merged = summ.merge(ref[["strategy", "budget"] + cols], on=["strategy", "budget"], suffixes=("", "_ref"))
        result = {"checked": True, "rows_compared": len(merged), "columns": {}}
        for c in cols:
            result["columns"][c] = bool(np.allclose(merged[c].astype(float).round(4), merged[f"{c}_ref"], rtol=1e-6, atol=1e-3))

        ref_p = read_csv(cfg.reference_participants_path)
        same_rows = len(ref_p) == len(participants) and (ref_p["customerID"].values == participants["customerID"].values).all() \
            and (ref_p["strategy"].values == participants["strategy"].values).all() and (ref_p["budget"].values == participants["budget"].values).all()
        result["participants_same_rows"] = bool(same_rows)
        result["participants_treated_equal"] = bool(same_rows and (ref_p["treated"].values == participants["treated"].values).all())
        result["participants_retained_equal"] = bool(same_rows and (ref_p["retained"].values == participants["retained"].values).all())
        result["passed"] = bool(len(merged) == len(summ) and all(result["columns"].values())
                                and result["participants_treated_equal"] and result["participants_retained_equal"])
        return result

    # main method 

    def initiate_experiment_analysis(self) -> ExperimentArtifact:
        try:
            cfg = self.config
            logger.info("Experiment analysis started")
            self.load_data()
            design = self.check_pilot_randomization()
            pilot, true_pilot = self.run_pilot()
            mc = self.run_multiple_comparisons()
            offer_econ = self.run_offer_economics()
            het = self.run_heterogeneity()

            self.check_optimizer_reproduces()
            ab, bal, participants, sel_cache = self.run_strategy_experiments()
            reps = self.run_repeated_experiments(sel_cache)
            tables = self.build_tables(pilot, mc, offer_econ, het, ab, reps)

            for name, (table, decimals) in tables.items():
                save_csv(table.assign(data_source=DATA_SOURCE_SIMULATED).round(decimals), cfg.output_dir / f"{name}.csv")
            participants = participants.assign(data_source=DATA_SOURCE_SIMULATED)
            save_csv(participants.round(4), cfg.output_dir / "campaign_experiment_results.csv")   # observable data only, no hidden truth
            summ = tables["ab_test_summary"][0]
            n_results = len(tables["statistical_test_results"][0]) + len(het)
            self.shapes.update({"strategy experiments": (len(ab), ab.shape[1]),
                                "participants (strategy A/B)": participants.shape,
                                "pilot participants": (len(self.camp4), 1),
                                "statistical results (32) + heterogeneity (3)": (n_results, 1)})
            self.steps_done.append(f"Saved result tables and the participants file to '{cfg.output_dir.name}/' "
                                   f"({n_results} test results, data_source = simulated)")

            parity = self.check_parity(summ, participants)
            primary = ab[ab["budget"] == self.primary].merge(reps[["strategy", "budget", "power", "ci_coverage"]], on=["strategy", "budget"])
            summary = {
                "data_source": DATA_SOURCE_SIMULATED,
                "note": "outcomes come from the simulator's stored potential outcomes; costs and CLV are illustrative",
                "pilot_design_checks": design, "pilot_true_effect": true_pilot,
                "pilot": pilot[["offer", "abs_lift", "ci_lo", "ci_hi", "p_z"]].round(4).to_dict("records"),
                "primary_budget": self.primary,
                "strategies_at_primary_budget": primary[["strategy", "n_selected", "abs_lift", "p_z", "est_profit", "real_profit",
                                                         "power", "ci_coverage"]].round(4).to_dict("records"),
                "n_experiments": 1 + len(ab), "n_participants": len(self.camp4) + len(participants), "n_results": n_results,
                "parity": parity}
            save_json(summary, cfg.summary_path)
            save_json({"seed": cfg.seed, "primary_budget": self.primary, "replications": cfg.exp_params["replications"],
                       "bootstrap_resamples": self.B,
                       "design": "pilot = randomized 4-arm campaign; strategy tests = 50/50 holdout within planned-offer strata on held-out customers",
                       "accounting": {"clv": "gross margin (tenure proxy)", "revenue": "margin / margin rate",
                                      "profit": "incremental margin - offer cost", "roi": "profit / cost"},
                       "notes": ["synthetic data: results validate the workflow, not real customer behaviour",
                                 "costs and CLV are illustrative",
                                 "business impact extrapolates the holdout lift to the full targeted list"]},
                      cfg.config_path)

            if parity["checked"]:
                self.steps_done.append(f"Parity check against notebook 05 files: passed = {parity['passed']}")
                if not parity["passed"]:
                    raise ParityCheckError(f"Experiment results differ from the notebook 05 files: {parity}")

            self.tables = {"pilot": pilot, "het": het, "primary": primary}
            return ExperimentArtifact(cfg.output_dir, cfg.summary_path, cfg.config_path, self.shapes, summary, parity)
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, ExperimentError, "Experiment analysis failed") from e


if __name__ == "__main__":
    analysis = ExperimentAnalysis()
    artifact = analysis.initiate_experiment_analysis()
    print_stage_summary("EXPERIMENT ANALYSIS", steps=analysis.steps_done, shapes=analysis.shapes)
    print("Pilot (offer vs control):")
    print(analysis.tables["pilot"][["comparison", "abs_lift", "ci_lo", "ci_hi", "p_z"]].round(4).to_string(index=False))
    print(f"\nStrategy A/B at the primary budget (Rs {artifact.summary['primary_budget']:,}):")
    print(analysis.tables["primary"][["strategy", "n_selected", "abs_lift", "p_z", "est_profit", "real_profit", "power", "ci_coverage"]]
          .round(3).to_string(index=False))
    print("\nHeterogeneity (fiber, no tech support vs others):")
    print(analysis.tables["het"][["offer", "lift_fiber_no_support", "lift_others", "difference", "p_holm"]].round(4).to_string(index=False))
    print("\nParity:", artifact.parity)