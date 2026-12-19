import pytest
from app.v11_research import (fit_time_weighted_strengths, dynamic_goal_rates,
                              bivariate_poisson_matrix, score_matrix_metrics)


def game(day, home, away, hs, aws):
    return {"sport":"football","event_time":f"2026-01-{day:02d}T12:00:00+00:00",
            "home_team":home,"away_team":away,"home_score":hs,"away_score":aws}


def test_time_decay_excludes_future_and_same_time_rows():
    rows=[game(1,"A","B",2,0),game(2,"B","A",0,1),game(3,"A","B",5,0)]
    fitted=fit_time_weighted_strengths(rows,"2026-01-03T12:00:00+00:00",min_team_games=1)
    assert fitted["historical_game_count"] == 2
    assert fitted["excluded_future_games"] == 1
    assert fitted["profiles"]["A"]["games"] == 2


def test_dynamic_goal_rates_positive():
    rows=[game(1,"A","B",2,0),game(2,"B","A",0,1),game(3,"A","B",1,0),game(4,"B","A",1,1)]
    fitted=fit_time_weighted_strengths(rows,"2026-01-05T12:00:00+00:00",min_team_games=1)
    home,away=dynamic_goal_rates("A","B",fitted)
    assert home > 0 and away > 0


def test_bivariate_poisson_is_normalized_and_has_draw_probability():
    matrix=bivariate_poisson_matrix(1.6,1.2,shared_lambda=0.2,max_goals=12)
    assert sum(map(sum,matrix)) == pytest.approx(1.0)
    metrics=score_matrix_metrics(matrix)
    assert metrics["home_win"]+metrics["draw"]+metrics["away_win"] == pytest.approx(1.0)
    assert metrics["draw"] > 0


def test_bivariate_poisson_rejects_invalid_shared_component():
    with pytest.raises(ValueError):
        bivariate_poisson_matrix(1.0,1.2,shared_lambda=1.0)


def test_paired_bootstrap_reports_uncertainty():
    from app.run_v11_research import _paired_bootstrap
    result=_paired_bootstrap([-0.01]*40,seed=7,iterations=200)
    assert result["n"]==40
    assert result["mean"]==pytest.approx(-0.01)
    assert result["ci_95"][1] < 0

def test_optional_xgboost_lightgbm_bakeoff_reports_availability_without_promotion():
    from app.v11_research import compare_optional_boosters
    import numpy as np
    rng = np.random.default_rng(29)
    x = rng.normal(size=(120, 5))
    home = 110 + 2*x[:, 0] + rng.normal(0, 3, 120)
    away = 108 + 1.5*x[:, 1] + rng.normal(0, 3, 120)
    report = compare_optional_boosters(x, home, away, train_end=90)
    assert report["protocol"] == "chronological_holdout_only_optional_candidate_check"
    assert report["test_rows"] == 30
    assert "ridge_reference" in report["candidates"]
    assert report["promotion_status"].startswith("NOT_PROMOTED")
    assert set(report["unavailable"]).issubset({"xgboost", "lightgbm"})

import pytest
from app.v11_research import build_goal_regression_examples


def test_football_goal_features_are_competition_local_and_same_day_batched():
    games=[]
    for day in range(1,6):
        games.append({"competition_id":"ENG_PL","event_id":f"a-{day}",
                      "event_time":f"2026-01-0{day}T12:00:00+00:00",
                      "home_team":"A","away_team":"B","home_score":2,"away_score":1})
    games.extend([
        {"competition_id":"ENG_PL","event_id":"same-1","event_time":"2026-01-06T12:00:00+00:00",
         "home_team":"A","away_team":"B","home_score":1,"away_score":0},
        {"competition_id":"ENG_PL","event_id":"same-2","event_time":"2026-01-06T12:00:00+00:00",
         "home_team":"B","away_team":"A","home_score":0,"away_score":2},
    ])
    x,home,away,dates=build_goal_regression_examples(games)
    assert x.shape==(2,20)
    assert dates==["2026-01-06","2026-01-06"]
    assert x[0,0:7]==pytest.approx(x[1,7:14])
    assert x[0,7:14]==pytest.approx(x[1,0:7])
    assert home.tolist()==[1.0,0.0]


def test_v11_production_simulator_returns_complete_market_probabilities():
    from app.market_simulation import simulate_football_v11
    result = simulate_football_v11(
        "v11-smoke-event", "FOOTBALL-V11-TEST", 1.65, 1.10,
        n_simulations=10_000,
    )
    assert result["simulation_method"] == "V11_time_decayed_bivariate_poisson"
    assert result["simulation_count"] == 10_000
    assert result["home_win_probability"] + result["draw_probability"] + result["away_win_probability"] == pytest.approx(1.0, abs=0.02)
    assert result["expected_total_goals"] > 0
    assert abs(sum(map(sum, result["score_matrix"])) - 1.0) < 1e-8
