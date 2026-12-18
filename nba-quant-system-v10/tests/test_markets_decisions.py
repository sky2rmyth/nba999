import pytest

from app.markets import Outcome, remove_vig_two_way, settle_spread, settle_total
from app.decision import expected_value_per_unit, evaluate_side, choose_best


def test_home_spread_negative_means_home_favorite():
    assert settle_spread(110, 105, -4.5, "home") is Outcome.WIN
    assert settle_spread(110, 105, -5.0, "home") is Outcome.PUSH
    assert settle_spread(110, 105, -5.5, "home") is Outcome.LOSS


def test_away_side_is_opposite():
    assert settle_spread(110, 105, -4.5, "away") is Outcome.LOSS
    assert settle_spread(110, 105, -5.5, "away") is Outcome.WIN


def test_total_push_and_direction():
    assert settle_total(110, 105, 215, "over") is Outcome.PUSH
    assert settle_total(110, 105, 214.5, "over") is Outcome.WIN
    assert settle_total(110, 105, 215.5, "under") is Outcome.WIN


def test_remove_vig_normalizes():
    probs = remove_vig_two_way(1.91, 1.91)
    assert probs.home == pytest.approx(0.5)
    assert probs.away == pytest.approx(0.5)


def test_expected_value():
    assert expected_value_per_unit(0.5, 2.0) == pytest.approx(0.0)


def test_decision_is_not_forced():
    weak = evaluate_side("total", "under", 0.51, 0.50, 1.91)
    assert not weak.recommendation
    assert choose_best([weak]) is None


def test_positive_edge_can_qualify():
    strong = evaluate_side("spread", "away", 0.60, 0.52, 1.95)
    assert strong.recommendation


def test_push_aware_quarter_line_ev():
    from app.decision import evaluate_two_sides
    result = evaluate_two_sides(
        "total", "OVER", "UNDER",
        win_a=0.5, win_b=0.0, push_probability=0.5,
        odds_a=2.0, odds_b=2.0, min_edge=0.0, min_ev=0.0,
    )
    assert result["decision"] == "OVER"
    assert result["sides"][0]["expected_value"] == pytest.approx(0.5)
    assert result["sides"][0]["conditional_probability"] == pytest.approx(1.0)
    assert result["sides"][1]["loss_probability"] == pytest.approx(0.5)
