from app.market_simulation import simulate_markets


def test_simulation_probabilities_are_empirical_and_reproducible():
    kwargs = dict(
        event_id="game-123",
        model_version="10.0.0",
        expected_home_score=112,
        expected_away_score=106,
        home_score_std=11,
        away_score_std=10,
        home_spread=-4.5,
        total_line=218.5,
        n_simulations=10000,
    )
    first = simulate_markets(**kwargs)
    second = simulate_markets(**kwargs)
    assert first == second
    assert first["simulation_count"] == 10000
    assert abs(first["home_win_probability"] + first["away_win_probability"] - 1) < 1e-12
    assert abs(first["home_cover_probability"] + first["away_cover_probability"] + first["spread_push_probability"] - 1) < 1e-12
    assert abs(first["over_probability"] + first["under_probability"] + first["total_push_probability"] - 1) < 1e-12


def test_market_simulation_does_not_force_under_or_away_bias():
    result = simulate_markets(
        event_id="game-456",
        model_version="10.0.0",
        expected_home_score=120,
        expected_away_score=100,
        home_score_std=8,
        away_score_std=8,
        home_spread=-2.5,
        total_line=210.5,
        n_simulations=10000,
    )
    assert result["home_cover_probability"] > result["away_cover_probability"]
    assert result["over_probability"] > result["under_probability"]
