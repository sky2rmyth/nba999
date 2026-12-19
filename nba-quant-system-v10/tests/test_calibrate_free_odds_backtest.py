from app.calibrate_free_odds_backtest import base_result, line_profit, moneyline_profit, raw_base_probability


def test_moneyline_settlement_converts_string_scores_to_numbers():
    assert moneyline_profit("113", "99", "home", 1.52) == 0.52
    assert moneyline_profit("113", "99", "away", 4.20) == -1.0
    assert moneyline_profit("99", "113", "away", 2.10) == 1.10


def test_home_spread_sign_and_quarter_line_settlement():
    row = {"actual_home_score": "119", "actual_away_score": "116", "line": "6.0"}
    assert base_result(row, "Spread") == 1
    row["line"] = "-6.0"
    assert base_result(row, "Spread") == 0
    assert abs(line_profit(119, 116, 6.0, "Spread", "home", 1.90) - 0.90) < 1e-9
    assert abs(line_profit(119, 116, -6.0, "Spread", "home", 1.90) + 1.0) < 1e-9


def test_total_quarter_line_and_push_are_handled():
    over = {"actual_home_score": "119", "actual_away_score": "116", "line": "234.25"}
    assert base_result(over, "Totals") == 1
    assert abs(line_profit(119, 116, 235.0, "Totals", "over", 1.90)) < 1e-9


def test_base_probability_reconstruction_for_opposite_side():
    row = {"model_side": "away", "model_p_win": "0.65", "model_p_push": "0.02", "model_p_loss": "0.33"}
    p_home, p_push = raw_base_probability(row, "Spread")
    assert abs(p_home - 0.33 / 0.98) < 1e-9
    assert p_push == 0.02

def test_probability_quality_reports_brier_logloss_and_reliability():
    from app.calibrate_free_odds_backtest import probability_quality
    report = probability_quality([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], bins=10)
    assert report["brier"] < 0.05
    assert report["log_loss"] < 0.25
    assert report["ece_10_bins"] < 0.2
    assert report["sample_count"] == 4
    assert sum(x["count"] for x in report["reliability_bins"]) == 4


def test_probability_quality_rejects_invalid_probabilities():
    import pytest
    from app.calibrate_free_odds_backtest import probability_quality
    with pytest.raises(ValueError):
        probability_quality([1.2, 0.4], [1, 0])

def test_flat_stake_roi_reports_bootstrap_interval():
    from app.calibrate_free_odds_backtest import add, finish
    acc={"bets":0,"wins":0,"losses":0,"pushes":0,"profit":0.0}
    for value in [0.5,-1.0,0.9,-1.0]*10:
        add(acc,value)
    report=finish(acc)
    assert report["bets"]==40
    assert len(report["flat_stake_roi_95_ci"])==2
    assert report["flat_stake_roi_95_ci"][0] <= report["flat_stake_roi"] <= report["flat_stake_roi_95_ci"][1]
