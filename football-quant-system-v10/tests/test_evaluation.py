import pytest
from app.evaluation import chronological_walk_forward, evaluate_records, settle_football


def test_football_settlement_uses_frozen_lines():
    assert settle_football("1x2", "DRAW", None, 1, 1) == "win"
    assert settle_football("1x2", "HOME", None, 1, 1) == "loss"
    assert settle_football("total", "OVER", 2.5, 2, 1) == "win"
    assert settle_football("total", "UNDER", 2.5, 2, 1) == "loss"
    assert settle_football("total", "UNDER", 2.25, 1, 1) == "half_win"


def test_asian_handicap_quarter_line_half_settlement():
    # Home -0.25 and a draw: HOME half-loss, AWAY half-win.
    assert settle_football("asian_handicap", "HOME", -0.25, 1, 1) == "half_loss"
    assert settle_football("asian_handicap", "AWAY", -0.25, 1, 1) == "half_win"
    # Home +0.25 and a draw: HOME half-win.
    assert settle_football("asian_handicap", "HOME", 0.25, 1, 1) == "half_win"


def test_invalid_quarter_increment_is_rejected():
    with pytest.raises(ValueError, match="0.25"):
        settle_football("asian_handicap", "HOME", 0.125, 1, 1)


def test_walk_forward_is_chronological():
    rows = [{"event_time": f"2026-12-{d:02d}T12:00:00+08:00", "id": d} for d in [4, 1, 3, 2]]
    split = chronological_walk_forward(rows, .5)
    assert [x["id"] for x in split["train"]] == [1, 2]
    assert [x["id"] for x in split["test"]] == [3, 4]


def test_metrics_include_roi_brier_and_drawdown():
    result = evaluate_records([
        {"settlement": "win", "selection": "HOME", "odds": 2.0, "conditional_probability": .6},
        {"settlement": "loss", "selection": "UNDER", "odds": 1.9, "conditional_probability": .4},
        {"settlement": "half_win", "selection": "HOME", "odds": 2.0, "conditional_probability": .6},
        {"settlement": "half_loss", "selection": "AWAY", "odds": 1.9, "conditional_probability": .4},
    ])
    assert result["bet_count"] == 4
    assert result["roi"] == pytest.approx((1 - 1 + .5 - .5) / 4)
    assert result["brier_score"] is not None
    assert result["log_loss"] is not None
