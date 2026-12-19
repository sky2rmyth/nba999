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
