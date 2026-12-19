from datetime import timedelta
import json
import sqlite3
from pathlib import Path

from scripts.run_prediction import run_capture_payload, normalize_titan007_structured_capture
from app.train_history import load_cached_games, game_time
from app.dataset_store import DatasetStore

ROOT = Path(__file__).resolve().parents[1]


def test_nba_v11_production_entry_runs_real_history_simulates_and_archives(tmp_path):
    games = load_cached_games(ROOT / "data" / "training" / "games.jsonl", "nba")
    assert len(games) >= 150
    counts = {}
    for game in games:
        counts[game["home_team"]] = counts.get(game["home_team"], 0) + 1
        counts[game["visitor_team"]] = counts.get(game["visitor_team"], 0) + 1
    teams = [team for team, count in counts.items() if count >= 5]
    assert len(teams) >= 2
    cutoff = max(game_time(game) for game in games) + timedelta(days=1)
    payload = {
        "snapshot_id": "nba-v11-e2e-smoke",
        "sport": "nba",
        "competition": "NBA",
        "event_id": "nba-v11-e2e-smoke",
        "event_time": cutoff.isoformat(),
        "captured_at": cutoff.isoformat(),
        "home_team": teams[0],
        "away_team": teams[1],
        "markets": [
            {"market": "moneyline", "line": 0, "home_odds": 1.9, "away_odds": 1.9},
            {"market": "spread", "line": -2.5, "home_odds": 1.9, "away_odds": 1.9,
             "direction_verified": True},
            {"market": "total", "line": 220.5, "over_odds": 1.9, "under_odds": 1.9},
        ],
    }
    database = tmp_path / "nba-v11-e2e.sqlite3"
    result = run_capture_payload(payload, games, database_path=str(database), n_simulations=10_000)
    assert result["sport"] == "nba"
    assert result["model_version"].startswith("NBA-V11")
    assert result["model_status"] == "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING"
    assert result["archive_counts"]["predictions"] >= 3
    with sqlite3.connect(database) as db:
        rows = db.execute("SELECT prediction_id, model_version, simulation_runs, prediction_json FROM predictions").fetchall()
    assert len(rows) >= 3
    assert all(row[1].startswith("NBA-V11") and row[2] == 10_000 for row in rows)
    assert all(json.loads(row[3])["simulation"]["simulation_count"] == 10_000 for row in rows)
    store = DatasetStore(database)
    store.settle(rows[0][0], "void", note="V11 end-to-end settlement smoke test")
    assert store.dataset_counts()["settlements"] == 1
    assert list((tmp_path / "events" / "settlements").glob("*.json"))


def test_nba_v11_runner_normalizes_real_titan007_capture_and_team_names():
    source = ROOT / "data" / "page-captures" / "729034.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    normalized = normalize_titan007_structured_capture(raw)
    assert normalized["home_team"] == "San Antonio Spurs"
    assert normalized["away_team"] == "Chicago Bulls"
    assert len(normalized["markets"]) == 44
    first_spread = normalized["markets"][0]
    assert first_spread["market"] == "spread"
    assert first_spread["line"] == -13.0
    assert first_spread["home_odds"] == 1.94
    assert first_spread["direction_verified"] is False


def test_nba_v11_production_entry_processes_real_spurs_bulls_page_capture(tmp_path):
    source = ROOT / "data" / "page-captures" / "729034.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    games = load_cached_games(ROOT / "data" / "training" / "games.jsonl", "nba")
    database = tmp_path / "nba-spurs-bulls-v11.sqlite3"
    result = run_capture_payload(raw, games, database_path=str(database), n_simulations=10_000)
    assert result["sport"] == "nba"
    assert result["model_version"].startswith("NBA-V11")
    assert result["event_id"] == "729034"
    assert result["archive_counts"]["predictions"] >= 80
    assert result["model_status"] == "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING"
    with sqlite3.connect(database) as db:
        snapshot = db.execute("SELECT home_team, away_team FROM page_snapshots").fetchone()
        count = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    assert snapshot == ("San Antonio Spurs", "Chicago Bulls")
    assert count >= 80
