import pytest

from app.evaluation import chronological_walk_forward, evaluate_records, settle_prediction


def test_settlement_uses_frozen_market_line():
    assert settle_prediction("spread", "HOME", -4.5, 110, 105) == "win"
    assert settle_prediction("spread", "AWAY", -4.5, 110, 105) == "loss"
    assert settle_prediction("spread", "HOME", -5, 110, 105) == "push"
    assert settle_prediction("total", "OVER", 190.5, 100, 95) == "win"
    assert settle_prediction("total", "UNDER", 195, 100, 95) == "push"


def test_no_bet_is_not_counted_as_a_bet():
    assert settle_prediction("total", "NO_BET", 190.5, 100, 95) == "void"


def test_walk_forward_splits_by_time_without_shuffle():
    rows = [
        {"event_time": f"2026-12-{day:02d}T12:00:00+08:00", "id": day}
        for day in [4, 1, 3, 2, 5]
    ]
    split = chronological_walk_forward(rows, train_fraction=.6)
    assert [r["id"] for r in split["train"]] == [1, 2, 3]
    assert [r["id"] for r in split["test"]] == [4, 5]


def test_walk_forward_requires_holdout():
    with pytest.raises(ValueError):
        chronological_walk_forward([{"event_time": "2026-12-01T12:00:00+08:00"}])


def test_metrics_include_roi_calibration_drawdown_and_only_comparable_clv():
    rows = [
        {"selection": "HOME", "market": "spread", "line": -4.5, "odds": 1.9,
         "conditional_probability": .6, "settlement_status": "win", "closing_line": -5.5},
        {"selection": "UNDER", "market": "total", "line": 195.5, "odds": 1.9,
         "conditional_probability": .55, "settlement_status": "loss"},
        {"selection": "OVER", "market": "total", "line": 188.5, "odds": 1.9,
         "conditional_probability": .58, "settlement_status": "push", "closing_line": 187.5},
    ]
    result = evaluate_records(rows)
    assert result["bet_count"] == 3
    assert result["wins"] == 1 and result["losses"] == 1
    assert result["roi"] == pytest.approx((.9 - 1.0) / 3)
    assert result["brier_score"] is not None
    assert result["log_loss"] is not None
    assert result["clv_sample_count"] == 2
    assert result["max_drawdown"] > 0


def test_quarter_spread_and_total_half_settlement():
    # Home -0.25: 50% at 0, 50% at -0.5. A draw is half loss for HOME.
    assert settle_prediction("spread", "HOME", -0.25, 100, 100) == "half_loss"
    assert settle_prediction("spread", "AWAY", -0.25, 100, 100) == "half_win"
    # Over 200.25 at exactly 200: half push at 200, half loss at 200.5.
    assert settle_prediction("total", "OVER", 200.25, 100, 100) == "half_loss"
    assert settle_prediction("total", "UNDER", 200.25, 100, 100) == "half_win"


def test_invalid_line_increment_is_rejected():
    with pytest.raises(ValueError, match="0.25"):
        settle_prediction("spread", "HOME", 1.125, 100, 100)


def test_settlement_rejects_selection_from_another_market():
    with pytest.raises(ValueError, match="does not belong"):
        settle_prediction("spread", "OVER", -4.5, 110, 105)
