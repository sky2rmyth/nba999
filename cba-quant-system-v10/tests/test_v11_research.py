import numpy as np
import pytest
from app.v11_research import elo_expected_score, elo_update, four_factors, pregame_four_factor_average, compare_score_regressors


def test_cba_elo_and_home_advantage():
    assert elo_expected_score(1500,1500,0) == pytest.approx(0.5)
    assert elo_expected_score(1500,1500,55) > 0.5
    h,a=elo_update(1500,1500,100,90,home_advantage=0)
    assert h>1500 and a<1500


def test_cba_four_factors_require_real_boxscore():
    x=four_factors({"fgm":35,"fg3m":8,"fga":75,"fta":18,"tov":11,"orb":12,"opp_drb":28})
    assert x["efg_pct"] == pytest.approx(39/75)
    assert x["ft_rate"] == pytest.approx(18/75)
    with pytest.raises(ValueError):
        four_factors({"fgm":35})


def test_cba_history_rejects_other_sports_and_future_rows():
    row={"sport":"cba","team":"A","event_time":"2026-01-01T00:00:00+00:00",
         "fgm":35,"fg3m":8,"fga":75,"fta":18,"tov":11,"orb":12,"opp_drb":28}
    future=dict(row,event_time="2026-01-03T00:00:00+00:00")
    got=pregame_four_factor_average([row,future],"A","2026-01-02T00:00:00+00:00")
    assert got["efg_pct"] == pytest.approx(39/75)
    with pytest.raises(ValueError):
        pregame_four_factor_average([dict(row,sport="nba")],"A","2026-01-02T00:00:00+00:00")


def test_cba_candidate_benchmark():
    x=np.arange(240,dtype=float).reshape(80,3)/10
    y=x[:,0]-x[:,1]
    result=compare_score_regressors(x,y+100,y+95,64)
    assert result["protocol"]=="chronological_holdout_plus_three_expanding_forward_folds"
    assert len(result["results"])==4
    assert len(result["forward_folds"])==3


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
