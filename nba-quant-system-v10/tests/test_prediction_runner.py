from unittest.mock import patch

import pytest

from scripts.run_prediction import run_capture_payload


def payload(sport="nba"):
    return {
        "snapshot_id": "runner-snapshot",
        "sport": sport,
        "competition": sport.upper(),
        "event_id": "runner-event",
        "event_time": "2026-12-20T19:00:00+08:00",
        "home_team": "Home",
        "away_team": "Away",
        "markets": [{"market": "total", "line": 220.5,
                     "over_odds": 1.91, "under_odds": 1.91}],
    }


def test_runner_rejects_non_nba_capture():
    with pytest.raises(ValueError, match="non-NBA"):
        run_capture_payload(payload("cba"), [], database_path="unused.sqlite")


def test_runner_forwards_validated_capture_and_history():
    games = [{"id": 1}]
    expected = {"sport": "nba", "model_status": "SCORE_BASELINE_NOT_BETTING_CALIBRATED"}
    with patch("scripts.run_prediction.run_nba_prediction_from_history", return_value=expected) as run:
        result = run_capture_payload(
            payload(), games, database_path="nba.sqlite", n_simulations=1234,
            raw_page_content="raw", code_commit="abc123",
        )
    assert result == expected
    run.assert_called_once()
    args, kwargs = run.call_args
    assert args == (payload(), games)
    assert kwargs["database_path"] == "nba.sqlite"
    assert kwargs["n_simulations"] == 1234
    assert kwargs["raw_page_content"] == "raw"
    assert kwargs["code_commit"] == "abc123"
