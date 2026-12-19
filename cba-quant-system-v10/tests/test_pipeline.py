import pytest

from app.pipeline import run_cba_prediction
from app.score_model import TeamProfile


def profiles():
    return {
        "广东": TeamProfile("广东", 94, 112, 105, 20, 20, 20),
        "浙江": TeamProfile("浙江", 96, 110, 108, 20, 20, 20),
    }


def snapshot():
    return {
        "snapshot_id": "cba-pipeline-snap-1", "sport": "cba",
        "competition": "CBA", "event_id": "cba-pipeline-game-1",
        "event_time": "2026-12-20T19:35:00+08:00",
        "home_team": "广东", "away_team": "浙江",
        "markets": [
            {"market": "spread", "line": -4.75, "direction_verified": True,
             "home_odds": 1.91, "away_odds": 1.91, "timing": "live"},
            {"market": "total", "line": 190.25, "over_odds": 1.90,
             "under_odds": 1.92, "timing": "live"},
        ],
    }


def test_pipeline_archives_snapshot_and_both_market_evaluations(tmp_path):
    result = run_cba_prediction(
        snapshot(), profiles(), league_pace=93, league_offensive_rating=108,
        home_court_points=3, database_path=str(tmp_path / "cba.sqlite"),
        n_simulations=10_000, raw_page_content="raw CBA page",
    )
    assert result["archive_counts"] == {"snapshots": 1, "predictions": 3, "settlements": 0}
    assert [x["market"] for x in result["results"]] == ["spread", "total", "moneyline"]
    assert all(x["status"] == "DIRECTIONAL_LEAN_ONLY" for x in result["results"])
    assert result["results"][0]["diagnostic_candidate"] in {"HOME", "AWAY"}
    assert result["results"][1]["diagnostic_candidate"] in {"OVER", "UNDER"}
    assert result["model_status"] == "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING"
    assert result["winner_prediction"]["selection"] in {"HOME", "AWAY"}
    assert 0.0 <= result["winner_prediction"]["probability"] <= 1.0
    assert result["results"][0]["simulation"]["spread_line_parts"] == [-5.0, -4.5]
    assert result["results"][1]["simulation"]["total_line_parts"] == [190.0, 190.5]
    assert all(x["selection"] in {"HOME", "AWAY", "OVER", "UNDER"} for x in result["results"])


def test_pipeline_refuses_missing_team_profile(tmp_path):
    with pytest.raises(ValueError, match="missing CBA TeamProfile"):
        run_cba_prediction(
            snapshot(), {"广东": profiles()["广东"]},
            league_pace=93, league_offensive_rating=108, home_court_points=3,
            database_path=str(tmp_path / "cba.sqlite"), n_simulations=10_000,
        )


def test_unverified_handicap_keeps_provisional_diagnostic_direction(tmp_path):
    data = snapshot()
    data["markets"][0]["direction_verified"] = False
    result = run_cba_prediction(
        data, profiles(), league_pace=93, league_offensive_rating=108,
        home_court_points=3, database_path=str(tmp_path / "cba.sqlite"),
        n_simulations=10_000,
    )
    spread = result["results"][0]
    assert spread["status"] == "DIRECTIONAL_LEAN_ONLY"
    assert spread["diagnostic_candidate"] in {"HOME", "AWAY"}
    assert spread["direction_verified"] is False
    assert "PROVISIONAL_ONLY" in spread["reason"]
    assert result["archive_counts"]["predictions"] == 3


def test_pipeline_can_fit_only_pre_event_history(tmp_path):
    from app.pipeline import run_cba_prediction_from_history

    games = []
    for day in range(1, 8):
        games.append({
            "sport": "cba", "event_id": f"history-{day}",
            "event_time": f"2026-12-{day:02d}T12:00:00+08:00",
            "home_team": "广东", "away_team": "浙江",
            "home_score": 100 + day, "away_score": 95,
            "home_possessions": 90, "away_possessions": 92,
        })
    data = snapshot()
    data["event_time"] = "2026-12-07T11:00:00+08:00"
    result = run_cba_prediction_from_history(
        data, games, database_path=str(tmp_path / "history-cba.sqlite"),
        min_team_games=5, n_simulations=10_000,
    )
    assert result["historical_fit"]["historical_game_count"] == 6
    assert result["historical_fit"]["excluded_future_games"] == 1
    assert result["historical_fit"]["teams_fitted"] == ["广东", "浙江"]


def test_moneyline_is_simulated_and_archived_as_diagnostic_hold(tmp_path):
    data = snapshot()
    data["markets"].append({"market":"moneyline","line":0,"home_odds":1.65,"away_odds":2.30})
    result = run_cba_prediction(
        data, profiles(), league_pace=93, league_offensive_rating=108,
        home_court_points=3, database_path=str(tmp_path / "cba-ml.sqlite"),
        n_simulations=10_000,
    )
    ml = next(x for x in result["results"] if x["market"] == "moneyline")
    assert ml["status"] == "DIRECTIONAL_LEAN_ONLY"
    assert ml["selection"] in {"HOME", "AWAY"}
    assert ml["diagnostic_candidate"] in {"HOME", "AWAY"}
    assert result["archive_counts"]["predictions"] == 3


def test_trained_cba_model_is_used_by_live_pipeline(tmp_path):
    import json
    import joblib
    from sklearn.dummy import DummyRegressor
    from app.pipeline import run_cba_prediction_from_trained_model

    games = []
    for day in range(1, 8):
        games.append({
            "id": day, "datetime": f"2026-12-{day:02d}T12:00:00+08:00",
            "status": "Final", "home_team": "广东", "visitor_team": "浙江",
            "home_team_score": 100 + day, "visitor_team_score": 95 + day % 3,
        })
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    x = [[0.0] * 17, [1.0] * 17]
    home_model = DummyRegressor(strategy="constant", constant=104).fit(x, [104, 104])
    away_model = DummyRegressor(strategy="constant", constant=98).fit(x, [98, 98])
    joblib.dump({"sport":"cba","model_version":"CBA-SCORE-TEST","training_samples":500,
                 "first_event":"2018-01-01T00:00:00+00:00","last_event":"2026-12-01T00:00:00+00:00",
                 "home_score_model":home_model,"away_score_model":away_model}, model_dir / "score_model.joblib")
    (model_dir / "training_metrics.json").write_text(json.dumps({
        "sport":"cba","final_holdout":{"home_score":{"residual_std":10.0,"rmse":10.5},
        "away_score":{"residual_std":11.0,"rmse":11.5},"residual_correlation":0.12}
    }))
    result = run_cba_prediction_from_trained_model(
        snapshot(), games, database_path=str(tmp_path / "trained-cba.sqlite"),
        model_dir=str(model_dir), n_simulations=10_000,
    )
    assert result["model_status"] == "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING"
    assert result["trained_model_audit"]["model_version"] == "CBA-SCORE-TEST"
    assert result["results"][0]["simulation"]["expected_home_score"] > 0
    assert result["archive_counts"]["predictions"] == 3

def test_cba_v11_entrypoint_persists_model_version_audit_and_predictions(tmp_path):
    import json
    import sqlite3
    from datetime import datetime, timedelta, timezone
    from app.pipeline import run_cba_prediction_from_history_v11

    games = []
    start = datetime(2026, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=8)))
    for day in range(210):
        games.append({
            "sport": "cba", "event_id": f"cba-v11-history-{day}",
            "datetime": (start + timedelta(days=day)).isoformat(),
            "status": "Final", "home_team": "广东", "visitor_team": "浙江",
            "home_team_score": 98 + day % 13, "visitor_team_score": 94 + day % 11,
        })
    data = snapshot()
    data["event_time"] = "2026-12-20T19:35:00+08:00"
    database = tmp_path / "cba-v11-audit.sqlite"
    result = run_cba_prediction_from_history_v11(
        data, games, database_path=str(database), min_training_rows=150,
        n_simulations=10_000, model_version="CBA-V11-RIDGE-ELO-TEST",
        code_commit="test-commit-cba-v11",
    )
    assert result["model_version"] == "CBA-V11-RIDGE-ELO-TEST"
    assert result["training_rows"] >= 150
    with sqlite3.connect(database) as db:
        rows = db.execute(
            "SELECT model_name, model_version, code_commit, market, prediction_json FROM predictions ORDER BY market"
        ).fetchall()
    assert len(rows) == 3
    for model_name, version, commit, market, raw in rows:
        payload = json.loads(raw)
        assert model_name == "CBA-V11-independent"
        assert version == "CBA-V11-RIDGE-ELO-TEST"
        assert commit == "test-commit-cba-v11"
        assert payload["market"] == market
        assert payload["model_audit"]["training_rows"] >= 150
        assert payload["model_audit"]["feature_count"] == 20
        assert payload["model_audit"]["fit_metrics"]["model_family"] == "standardized_ridge"
        assert payload["simulation"]["simulation_count"] == 10_000
