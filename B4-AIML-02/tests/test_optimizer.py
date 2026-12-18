import itertools

import numpy as np
import pandas as pd
import pytest

from src.components.offer_optimizer import OfferOptimizer
from src.constants import OPT_PARAMS

optimizer = OfferOptimizer()


def make_matrix() -> pd.DataFrame:
    rows = [
        # cust_id, offer, eligible, net_value, cost
        (0, "d10", True, 50.0, 100.0), (0, "upg", True, 80.0, 150.0),
        (1, "d10", True, 30.0, 100.0), (1, "upg", True, 40.0, 150.0),
        (2, "d10", False, 500.0, 100.0), (2, "upg", False, 500.0, 150.0),    # not eligible
        (3, "d10", True, -20.0, 100.0), (3, "upg", True, -10.0, 150.0),      # negative net value
    ]
    return pd.DataFrame(rows, columns=["cust_id", "offer", "eligible", "net_value", "cost"])


def test_known_optimum():
    # budget 250: best is customer 0 -> upgrade (80) plus customer 1 -> 10% discount (30) = 110
    A, status, objective = optimizer.optimize(make_matrix(), 250)
    assert status == "Optimal"
    assert set(zip(A["cust_id"], A["offer"])) == {(0, "upg"), (1, "d10")}
    assert A["net_value"].sum() == pytest.approx(110.0)
    assert objective == pytest.approx(110.0)


def test_budget_is_respected():
    A, _, _ = optimizer.optimize(make_matrix(), 250)
    assert A["cost"].sum() <= 250


def test_one_offer_per_customer():
    A, _, _ = optimizer.optimize(make_matrix(), 1000)
    assert A["cust_id"].is_unique


def test_ineligible_and_negative_value_pairs_are_never_chosen():
    A, _, _ = optimizer.optimize(make_matrix(), 1000)
    assert 2 not in set(A["cust_id"])      # not eligible
    assert 3 not in set(A["cust_id"])      # negative net value for every offer


def test_capacity_limit():
    A, status, _ = optimizer.optimize(make_matrix(), 1000, max_qty={"upg": 0})
    assert status == "Optimal"
    assert (A["offer"] == "upg").sum() == 0
    assert len(A) == 2


def test_impossible_minimum_is_infeasible():
    # only customers 0 and 1 can be contacted, so 3 contacts cannot be reached
    _, status, _ = optimizer.optimize(make_matrix(), 1000, min_contacts=3)
    assert status != "Optimal"


def brute_force(M: pd.DataFrame, budget: float) -> float:
    cand = M[M["eligible"] & (M["net_value"] > 0)]
    nv, cs = cand["net_value"].to_dict(), cand["cost"].to_dict()
    options = [[None] + list(g.index) for _, g in cand.groupby("cust_id")]
    best = 0.0
    for combo in itertools.product(*options):
        keys = [k for k in combo if k is not None]
        if sum(cs[k] for k in keys) <= budget:
            best = max(best, sum(nv[k] for k in keys))
    return best


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_matches_brute_force_on_small_random_problems(seed):
    rng = np.random.default_rng(seed)
    costs = {"d10": 100.0, "d20": 200.0, "upg": 150.0}
    rows = [(c, o, True, float(rng.normal(40, 60)), costs[o]) for c in range(6) for o in costs]
    M = pd.DataFrame(rows, columns=["cust_id", "offer", "eligible", "net_value", "cost"])
    A, _, _ = optimizer.optimize(M, 450)
    assert A["net_value"].sum() == pytest.approx(brute_force(M, 450), abs=1e-6)


def test_clv_proxy_follows_the_documented_formula():
    p = OPT_PARAMS
    df = pd.DataFrame({"MonthlyCharges": [100.0, 100.0, 100.0], "tenure": [0, 40, 100]})
    months = np.clip(p["horizon_months"] + p["tenure_months_slope"] * df["tenure"].to_numpy(),
                     p["horizon_months"], p["max_months"])
    expected = 100.0 * p["inr_per_unit"] * p["margin"] * months
    assert optimizer.clv_proxy(df) == pytest.approx(expected)
    assert optimizer.clv_proxy(df)[2] == pytest.approx(100.0 * p["inr_per_unit"] * p["margin"] * p["max_months"])   # capped


def test_eligibility_rules():
    df = pd.DataFrame({"Contract": ["Two year", "Month-to-month", "One year"],
                       "InternetService": ["DSL", "DSL", "No"]})
    ok = optimizer.eligibility(df)
    assert list(ok["d10"]) == [False, True, True]       # two-year contracts get no offer
    assert list(ok["upg"]) == [False, True, False]      # the upgrade also needs an internet service