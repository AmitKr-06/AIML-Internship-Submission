import numpy as np
import pytest

from src.components.experiment_analysis import bh, holm, lift_tests


def test_holm_known_example():
    # sorted p: 0.005, 0.01, 0.03, 0.04 -> 0.02, 0.03, 0.06, 0.06
    adjusted = holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_bh_known_example():
    adjusted = bh([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_adjusted_p_values_stay_valid():
    p = np.array([0.001, 0.2, 0.049, 0.8, 0.03])
    holm_p, bh_p = holm(p), bh(p)
    assert (holm_p >= p).all() and (bh_p >= p).all()     # adjustment never lowers a p-value
    assert (bh_p <= holm_p + 1e-12).all()                # BH is less strict than Holm
    assert holm_p.max() <= 1.0 and bh_p.max() <= 1.0


def test_lift_tests_known_example():
    treated = np.array([1] * 80 + [0] * 20)              # retention 0.8
    control = np.array([1] * 60 + [0] * 40)              # retention 0.6
    result = lift_tests(treated, control, None, boot=False)
    assert result["abs_lift"] == pytest.approx(0.2)
    assert result["rel_lift_pct"] == pytest.approx(100 * 0.2 / 0.6)
    assert result["z"] == pytest.approx(3.086, rel=1e-3)
    assert 0.001 < result["p_z"] < 0.01
    assert result["ci_lo"] < 0.2 < result["ci_hi"]


def test_lift_tests_identical_groups_have_no_effect():
    group = np.array([1] * 70 + [0] * 30)
    result = lift_tests(group, group.copy(), None, boot=False)
    assert result["abs_lift"] == pytest.approx(0.0)
    assert result["p_z"] == pytest.approx(1.0)


def test_lift_tests_bootstrap_interval_contains_the_lift():
    treated = np.array([1] * 80 + [0] * 20)
    control = np.array([1] * 60 + [0] * 40)
    result = lift_tests(treated, control, np.random.default_rng(0), B=300, boot=True)
    assert result["boot_lo"] < result["abs_lift"] < result["boot_hi"]