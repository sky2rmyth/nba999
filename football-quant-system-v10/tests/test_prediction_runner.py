from unittest.mock import patch

import pytest

from scripts.run_prediction import run_capture_payload


def payload(sport="football"):
    return {
        "snapshot_id": "runner-snapshot",
        "sport": sport,
        "competition": "EPL",
        "competition_code": "ENG_PL",
        "season": "2026-27",
        "stage": "league",
        "event_id": "runner-event",
        "event_time": "2026-12-20T19:00:00+08:00",
        "home_team": "Home",
        "away_team": "Away",
        "markets": [{"market": "total", "line": 2.5,
                     "odds_over": 1.91, "odds_under": 1.91}],
    }


def test_runner_rejects_non_football_capture():
    with pytest.raises(ValueError, match="non-football"):
        run_capture_payload(payload("nba"), database_path="unused.sqlite")


def test_runner_uses_football_v11_pipeline_and_bundled_history():
    expected = {"sport": "football", "status": "BASELINE_HOLD_NOT_CALIBRATED"}
    with patch("scripts.run_prediction.run_football_prediction", return_value=expected) as run:
        result = run_capture_payload(
            payload(), database_path="football.sqlite", n_simulations=9876,
            raw_page_content="raw", code_commit="abc123",
        )
    assert result == expected
    run.assert_called_once()
    args, kwargs = run.call_args
    assert args == (payload(), None)
    assert kwargs["database_path"] == "football.sqlite"
    assert kwargs["n_simulations"] == 9876
    assert kwargs["raw_page_content"] == "raw"
    assert kwargs["code_commit"] == "abc123"


def test_runner_does_not_duplicate_an_already_archived_snapshot(tmp_path):
    import sqlite3

    database = tmp_path / "archive.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE predictions (snapshot_id TEXT, prediction_id TEXT, predicted_at TEXT)")
        db.execute("INSERT INTO predictions VALUES (?, ?, ?)",
                   ("runner-snapshot", "existing-prediction", "2026-12-20T00:00:00+00:00"))

    result = run_capture_payload(
        payload(), 
        database_path=str(database),
    )
    assert result["status"] == "ALREADY_ARCHIVED"
    assert result["existing_prediction_ids"] == ["existing-prediction"]
