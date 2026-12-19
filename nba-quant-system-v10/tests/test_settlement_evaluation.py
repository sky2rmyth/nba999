import pytest
from app.evaluation import evaluate_records, settle_prediction, split_line


def test_quarter_line_split():
    assert split_line(-4.75) == (-5.0, -4.5)
    assert split_line(2.25) == (2.0, 2.5)
    assert split_line(3.5) == (3.5,)


def test_spread_quarter_line_half_settlement():
    assert settle_prediction("spread", "HOME", -0.25, 100, 100) == "half_loss"
    assert settle_prediction("spread", "AWAY", -0.25, 100, 100) == "half_win"
    assert settle_prediction("spread", "HOME", 0.25, 100, 100) == "half_win"


def test_total_quarter_line_half_settlement():
    assert settle_prediction("total", "OVER", 200.25, 100, 100) == "half_loss"
    assert settle_prediction("total", "UNDER", 200.25, 100, 100) == "half_win"


def test_invalid_increment_and_market_selection_rejected():
    with pytest.raises(ValueError, match="0.25"):
        split_line(1.125)
    with pytest.raises(ValueError, match="does not belong"):
        settle_prediction("spread", "OVER", -4.5, 110, 105)


def test_half_stakes_are_reflected_in_roi():
    result = evaluate_records([
        {"selection":"HOME","odds":2.0,"settlement_status":"half_win","conditional_probability":.6},
        {"selection":"AWAY","odds":2.0,"settlement_status":"half_loss","conditional_probability":.4},
    ])
    assert result["bet_count"] == 2
    assert result["net_units"] == pytest.approx(0.0)
    assert result["roi"] == pytest.approx(0.0)
    assert result["half_wins"] == 1 and result["half_losses"] == 1
