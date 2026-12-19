import pytest
from app.player_data import build_rapm_design_matrix, fit_weighted_rapm, normalize_team_pair


def test_normalize_nba_team_boxscores_computes_four_factors():
    game = {
        "sport": "nba", "event_id": "g1", "event_time": "2026-01-01T00:00:00Z",
        "home_team": "A", "away_team": "B",
        "home_box": {"fgm": 40, "fg3m": 12, "fga": 85, "fta": 20, "tov": 12, "orb": 10, "drb": 30},
        "away_box": {"fgm": 38, "fg3m": 9, "fga": 82, "fta": 18, "tov": 14, "orb": 8, "drb": 29},
    }
    rows = normalize_team_pair(game)
    assert len(rows) == 2
    assert rows[0]["efg_pct"] == pytest.approx(0.5411764706)
    assert rows[0]["orb_pct"] == pytest.approx(10 / 39)
    assert rows[0]["opp_drb"] == 29
    assert rows[1]["opp_drb"] == 30


def test_rapm_signed_design_matrix_and_weighted_fit():
    stints = []
    for i in range(12):
        stints.append({
            "home_lineup": ["1","2","3","4","5"],
            "away_lineup": ["6","7","8","9","10"],
            "possessions": 10 + i, "home_points": 12 + i % 3,
            "away_points": 8,
        })
    x, y, weights, players = build_rapm_design_matrix(stints)
    assert x.shape == (12, 10)
    assert set(x[0, :]) == {-1.0, 1.0}
    assert weights[0] == 10
    fitted = fit_weighted_rapm(stints, alpha=10)
    assert fitted["stint_count"] == 12
    assert len(fitted["player_ids"]) == 10
    assert fitted["model"].predict(x[:2]).shape == (2,)


def test_rapm_rejects_bad_stint():
    with pytest.raises(ValueError):
        build_rapm_design_matrix([{"home_lineup":["1"],"away_lineup":["2"],"possessions":0,
                                   "home_points":1,"away_points":0}])


def test_nba_player_minute_aggregation_accepts_mm_ss():
    from app.player_data import aggregate_player_minutes
    got = aggregate_player_minutes([
        {"personId": 1, "minutes": "12:30"},
        {"personId": 1, "minutes": "10:15"},
        {"personId": 2, "minutes": "00:00"},
    ])
    assert got == {"1": 22.75}
