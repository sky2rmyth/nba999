import json
import sqlite3
from pathlib import Path

from scripts.run_prediction import run_capture_payload
from app.dataset_store import FootballDatasetStore

ROOT = Path(__file__).resolve().parents[1]


def test_football_v11_production_entry_uses_cc0_history_simulates_and_archives(tmp_path):
    payload = {
        "snapshot_id": "football-v11-e2e-smoke",
        "sport": "football",
        "competition": "EPL",
        "competition_code": "ENG_PL",
        "season": "2026-27",
        "stage": "league",
        "event_id": "football-v11-e2e-smoke",
        "event_time": "2026-12-20T12:00:00+00:00",
        "captured_at": "2026-12-19T00:00:00+00:00",
        "home_team": "Arsenal FC",
        "away_team": "Chelsea FC",
        "markets": [
            {"market": "1x2", "odds_home": 2.0, "odds_draw": 3.5, "odds_away": 3.8},
            {"market": "asian_handicap", "line": -0.5, "odds_home": 1.9, "odds_away": 1.95,
             "direction_verified": True},
            {"market": "total", "line": 2.5, "odds_over": 1.9, "odds_under": 1.95},
        ],
    }
    database = tmp_path / "football-v11-e2e.sqlite3"
    result = run_capture_payload(payload, database_path=str(database), n_simulations=10_000)
    assert result["sport"] == "football"
    assert result["model_version"].startswith("FOOTBALL-V11")
    assert result["status"] == "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING"
    assert result["simulation"]["simulation_method"] == "V11_time_decayed_bivariate_poisson"
    assert len(result["results"]) >= 3
    assert result["archive_counts"]["predictions"] >= 3
    with sqlite3.connect(database) as db:
        rows = db.execute("SELECT prediction_id, model_version, prediction_json FROM predictions").fetchall()
    assert len(rows) >= 3
    assert all(row[1].startswith("FOOTBALL-V11") for row in rows)
    assert all(json.loads(row[2])["simulation"]["simulation_method"] == "V11_time_decayed_bivariate_poisson" for row in rows)
    store = FootballDatasetStore(str(database))
    store.settle(rows[0][0], "void", note="V11 end-to-end settlement smoke test")
    assert store.counts()["settlements"] == 1
    assert list((tmp_path / "events" / "settlements").glob("*.json"))
