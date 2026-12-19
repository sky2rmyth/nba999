from app.pipeline import run_nba_prediction_from_history


def history_rows(n=210):
    rows = []
    for day in range(n):
        rows.append({
            "id": day + 1,
            "datetime": f"2026-01-{(day % 28) + 1:02d}T12:00:00+00:00",
            "status": "Final",
            "home_team": "Boston Celtics",
            "visitor_team": "Miami Heat",
            "home_team_score": 105 + (day % 17),
            "visitor_team_score": 98 + (day % 13),
        })
    # Make chronology unique and strictly increasing.
    from datetime import datetime, timedelta, timezone
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for i, row in enumerate(rows):
        row["datetime"] = (start + timedelta(days=i)).isoformat()
    return rows


def snapshot():
    return {
        "snapshot_id": "nba-pipeline-snap-1", "sport": "nba",
        "competition": "NBA", "event_id": "nba-future-1",
        "event_time": "2026-10-01T19:30:00+00:00",
        "home_team": "Boston Celtics", "away_team": "Miami Heat",
        "markets": [
            {"market": "spread", "line": -4.75, "direction_verified": True,
             "home_odds": 1.91, "away_odds": 1.91},
            {"market": "total", "line": 220.25, "over_odds": 1.90,
             "under_odds": 1.92},
        ],
    }


def test_nba_pipeline_simulates_both_markets_and_archives_as_hold(tmp_path):
    rows = history_rows()
    rows.append({
        "id": 999, "datetime": "2026-10-02T12:00:00+00:00", "status": "Final",
        "home_team": "Boston Celtics", "visitor_team": "Miami Heat",
        "home_team_score": 160, "visitor_team_score": 100,
    })
    result = run_nba_prediction_from_history(
        snapshot(), rows, database_path=str(tmp_path / "nba.sqlite"),
        min_training_rows=150, n_simulations=10_000,
    )
    assert result["model_status"] == "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING"
    assert result["winner_prediction"]["selection"] in {"HOME", "AWAY"}
    assert 0.0 <= result["winner_prediction"]["probability"] <= 1.0
    assert result["historical_fit"]["excluded_future_games"] == 1
    assert result["archive_counts"] == {"snapshots": 1, "predictions": 3, "settlements": 0}
    assert all(x["status"] == "DIRECTIONAL_LEAN_ONLY" for x in result["results"])
    assert result["results"][0]["diagnostic_candidate"] in {"HOME", "AWAY"}
    assert result["results"][1]["diagnostic_candidate"] in {"OVER", "UNDER"}
    assert all(x["simulation"]["simulation_count"] == 10_000 for x in result["results"])
    assert result["results"][0]["simulation"]["spread_line_parts"] == [-5.0, -4.5]
    assert result["results"][1]["simulation"]["total_line_parts"] == [220.0, 220.5]


def test_nba_pipeline_keeps_provisional_direction_for_unverified_handicap(tmp_path):
    data = snapshot()
    data["markets"][0]["direction_verified"] = False
    result = run_nba_prediction_from_history(
        data, history_rows(), database_path=str(tmp_path / "nba-unverified.sqlite"),
        min_training_rows=150, n_simulations=10_000,
    )
    assert result["results"][0]["status"] == "DIRECTIONAL_LEAN_ONLY"
    assert result["results"][0]["diagnostic_candidate"] in {"HOME", "AWAY"}
    assert result["results"][0]["direction_verified"] is False
    assert "PROVISIONAL_ONLY" in result["results"][0]["reason"]
    assert result["archive_counts"]["predictions"] == 3


def test_moneyline_is_simulated_and_archived_as_diagnostic_hold(tmp_path):
    data = snapshot()
    data["markets"].append({"market":"moneyline","line":0,"home_odds":1.65,"away_odds":2.30})
    result = run_nba_prediction_from_history(
        data, history_rows(), database_path=str(tmp_path / "nba-ml.sqlite"),
        min_training_rows=150, n_simulations=10_000,
    )
    ml = next(x for x in result["results"] if x["market"] == "moneyline")
    assert ml["status"] == "DIRECTIONAL_LEAN_ONLY"
    assert ml["selection"] in {"HOME", "AWAY"}
    assert ml["diagnostic_candidate"] in {"HOME", "AWAY"}
    assert result["archive_counts"]["predictions"] == 3

def test_v11_entrypoint_persists_model_version_audit_and_market_predictions(tmp_path):
    import json
    import sqlite3
    from app.pipeline import run_nba_prediction_from_history

    database = tmp_path / "nba-v11-audit.sqlite"
    result = run_nba_prediction_from_history(
        snapshot(), history_rows(), database_path=str(database),
        min_training_rows=150, n_simulations=10_000,
        model_version="NBA-V11-RIDGE-ELO-TEST",
        code_commit="test-commit-nba-v11",
    )
    assert result["model_version"] == "NBA-V11-RIDGE-ELO-TEST"
    with sqlite3.connect(database) as db:
        rows = db.execute(
            "SELECT model_name, model_version, code_commit, market, prediction_json FROM predictions ORDER BY market"
        ).fetchall()
    assert len(rows) == 3
    for model_name, version, commit, market, raw in rows:
        payload = json.loads(raw)
        assert model_name == "NBA-V11-independent"
        assert version == "NBA-V11-RIDGE-ELO-TEST"
        assert commit == "test-commit-nba-v11"
        assert payload["market"] == market
        assert payload["model_audit"]["training_rows"] >= 150
        assert payload["model_audit"]["feature_count"] == 20
        assert payload["model_audit"]["fit_metrics"]["model_family"] == "standardized_ridge"
        assert payload["simulation"]["simulation_count"] == 10_000
