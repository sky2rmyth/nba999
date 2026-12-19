from unittest.mock import patch

import pytest

from scripts.run_prediction import run_capture_payload


def payload(sport="cba"):
    return {
        "snapshot_id": "runner-snapshot",
        "sport": sport,
        "competition": sport.upper(),
        "event_id": "runner-event",
        "event_time": "2026-12-20T19:00:00+08:00",
        "home_team": "Home",
        "away_team": "Away",
        "markets": [{"market": "total", "line": 190.5,
                     "over_odds": 1.91, "under_odds": 1.91}],
    }


def test_runner_rejects_non_cba_capture():
    with pytest.raises(ValueError, match="non-CBA"):
        run_capture_payload(payload("nba"), [], database_path="unused.sqlite")


def test_runner_uses_cba_trained_model_pipeline():
    games = [{"id": 1}]
    expected = {"sport": "cba", "model_status": "TRAINED_SCORE_BASELINE_NOT_BETTING_CALIBRATED"}
    with patch("scripts.run_prediction.run_cba_prediction_from_trained_model", return_value=expected) as run:
        result = run_capture_payload(
            payload(), games, database_path="cba.sqlite", model_dir="models",
            n_simulations=4321, raw_page_content="raw", code_commit="def456",
        )
    assert result == expected
    run.assert_called_once()
    args, kwargs = run.call_args
    assert args == (payload(), games)
    assert kwargs["database_path"] == "cba.sqlite"
    assert kwargs["model_dir"] == "models"
    assert kwargs["n_simulations"] == 4321
    assert kwargs["raw_page_content"] == "raw"
    assert kwargs["code_commit"] == "def456"


def test_runner_does_not_duplicate_an_already_archived_snapshot(tmp_path):
    import sqlite3

    database = tmp_path / "archive.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE predictions (snapshot_id TEXT, prediction_id TEXT, predicted_at TEXT)")
        db.execute("INSERT INTO predictions VALUES (?, ?, ?)",
                   ("runner-snapshot", "existing-prediction", "2026-12-20T00:00:00+00:00"))

    result = run_capture_payload(
        payload(), [],
        database_path=str(database),
    )
    assert result["status"] == "ALREADY_ARCHIVED"
    assert result["existing_prediction_ids"] == ["existing-prediction"]
