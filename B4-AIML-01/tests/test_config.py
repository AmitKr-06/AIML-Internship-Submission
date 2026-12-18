from src.config import get_config


def test_policy_limits_come_from_the_contract():
    p = get_config().policy
    assert p.max_bytes == 25 * 1024 * 1024
    assert p.max_pixels == 60_000_000
    assert "JPEG" in p.allowed_formats


def test_severity_section_is_parsed():
    s = get_config().severity_and_cost
    assert s is not None
    assert len(s.features) == 24
    assert s.class_order == ("minor", "moderate", "severe")
    assert s.low_below < s.high_at_or_above
    assert abs(s.low_below - 0.15) < 1e-9 and s.high_at_or_above == 0.7
    assert s.yolo_conf == 0.3
    assert s.severity_multipliers == (1.0, 1.6, 2.5)
    assert set(s.cost_table_inr) == {"dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"}


def test_severity_weights_exist():
    s = get_config().severity_and_cost
    assert s.risk_weights_path.exists() and s.severity_weights_path.exists()