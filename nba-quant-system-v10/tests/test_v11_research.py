import numpy as np
import pytest
from app.v11_research import (elo_expected_score, elo_update, four_factors,
                              pregame_four_factor_average, fit_rapm,
                              compare_score_regressors)


def test_elo_is_symmetric_and_updates_winner_up():
    p = elo_expected_score(1500, 1500, 0)
    assert p == pytest.approx(0.5)
    h, a = elo_update(1500, 1500, 110, 100, home_advantage=0)
    assert h > 1500 and a < 1500
    assert elo_expected_score(1500, 1500, 0) + elo_expected_score(1500, 1500, 0) == pytest.approx(1)


def test_four_factors():
    result = four_factors({"fgm":40,"fg3m":10,"fga":80,"fta":20,"tov":12,"orb":10,"opp_drb":30})
    assert result["efg_pct"] == pytest.approx(0.5625)
    assert 0 <= result["tov_pct"] <= 1
    assert result["orb_pct"] == pytest.approx(0.25)


def test_four_factor_history_excludes_future_and_same_time():
    rows = [
        {"team":"A","event_time":"2026-01-01T10:00:00+00:00","fgm":40,"fg3m":10,"fga":80,"fta":20,"tov":10,"orb":10,"opp_drb":30},
        {"team":"A","event_time":"2026-01-03T10:00:00+00:00","fgm":50,"fg3m":20,"fga":80,"fta":20,"tov":10,"orb":10,"opp_drb":30},
    ]
    got = pregame_four_factor_average(rows, "A", "2026-01-02T10:00:00+00:00")
    assert got["efg_pct"] == pytest.approx(0.5625)


def test_rapm_and_score_bakeoff_are_finite():
    x = np.arange(240, dtype=float).reshape(80,3) / 10
    y = x[:,0] - x[:,1]
    model = fit_rapm(x, y, alpha=1)
    assert model.predict(x[:2]).shape == (2,)
    report = compare_score_regressors(x, y + 100, y + 95, 64)
    assert report["protocol"] == "chronological_holdout_plus_three_expanding_forward_folds"
    assert set(report["results"]) == {"ridge","extra_trees","random_forest","hist_gradient_boosting"}
    assert len(report["forward_folds"]) == 3


def test_invalid_boxscore_rejected():
    with pytest.raises(ValueError):
        four_factors({"fgm":2})


def test_pregame_builder_batches_identical_timestamps():
    from app.v11_research import build_pregame_score_examples
    games=[]
    for day in range(1,6):
        games.append({"datetime":f"2026-01-{day:02d}T12:00:00+00:00","home_team":"A","visitor_team":"C",
                      "home_team_score":100+day,"visitor_team_score":90})
        games.append({"datetime":f"2026-01-{day:02d}T13:00:00+00:00","home_team":"B","visitor_team":"C",
                      "home_team_score":80+day,"visitor_team_score":90})
    games.extend([
        {"datetime":"2026-01-07T12:00:00+00:00","home_team":"A","visitor_team":"B","home_team_score":110,"visitor_team_score":95},
        {"datetime":"2026-01-07T12:00:00+00:00","home_team":"B","visitor_team":"A","home_team_score":96,"visitor_team_score":109},
    ])
    x, yh, ya, dates=build_pregame_score_examples(games)
    assert x.shape == (2,17)
    assert x[0,0] == pytest.approx(x[1,7])
    assert x[0,7] == pytest.approx(x[1,0])
    assert len(yh)==len(ya)==len(dates)==2


def test_elo_augmented_features_add_three_pregame_columns():
    from app.v11_research import build_pregame_score_examples
    games=[]
    for day in range(1,6):
        games.append({"datetime":f"2026-01-{day:02d}T12:00:00+00:00","home_team":"A","visitor_team":"C",
                      "home_team_score":100+day,"visitor_team_score":90})
        games.append({"datetime":f"2026-01-{day:02d}T13:00:00+00:00","home_team":"B","visitor_team":"C",
                      "home_team_score":80+day,"visitor_team_score":90})
    games.append({"datetime":"2026-01-07T12:00:00+00:00","home_team":"A","visitor_team":"B",
                  "home_team_score":110,"visitor_team_score":95})
    x, yh, ya, dates=build_pregame_score_examples(games,include_elo=True)
    assert x.shape == (1,20)
    assert x[0,17] != x[0,18]
    assert 0 < x[0,19] < 1


def test_live_feature_builder_matches_20_column_contract_and_excludes_future():
    from app.v11_research import build_live_score_features
    games=[]
    for day in range(1,6):
        games.append({"datetime":f"2026-01-{day:02d}T12:00:00+00:00","home_team":"A","visitor_team":"C",
                      "home_team_score":100+day,"visitor_team_score":90})
        games.append({"datetime":f"2026-01-{day:02d}T13:00:00+00:00","home_team":"B","visitor_team":"C",
                      "home_team_score":80+day,"visitor_team_score":90})
    games.append({"datetime":"2026-01-07T12:00:00+00:00","home_team":"A","visitor_team":"B",
                  "home_team_score":110,"visitor_team_score":95})
    x,audit=build_live_score_features(games,"A","B","2026-01-07T12:00:00+00:00")
    assert x.shape==(1,20)
    assert audit["excluded_future_games"]==1
    assert audit["feature_count"]==20


def test_v11_ridge_score_fitter_uses_paired_validation_residuals():
    from app.v11_research import fit_v11_ridge_score_models
    rng=np.random.default_rng(17)
    x=rng.normal(size=(250,20))
    home=110+2*x[:,0]-x[:,17]*0.01+rng.normal(0,5,250)
    away=108+1.5*x[:,1]+rng.normal(0,5,250)
    hm,am,hs,aws,corr,metrics,residuals=fit_v11_ridge_score_models(x,home,away)
    assert hm.predict(x[:3]).shape==(3,)
    assert am.predict(x[:3]).shape==(3,)
    assert hs>=5 and aws>=5
    assert residuals.shape==(50,2)
    assert metrics["feature_count"]==20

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
