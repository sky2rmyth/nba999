from app.archive_page import archive_football_snapshot
from app.dataset_store import FootballDatasetStore


def test_archive_football_snapshot_persists_bookmaker_and_historical_rows(tmp_path):
    payload = {
        "snapshot_id": "football-snap-1", "sport": "football",
        "competition": "English Premier League", "competition_code": "ENG_PL",
        "event_id": "football-game-1", "event_time": "2026-12-20T15:00:00Z",
        "captured_at": "2026-12-19T12:00:00Z",
        "home_team": "Arsenal", "away_team": "Chelsea",
        "markets": [
            {"market": "1x2", "line": None, "odds_home": 2.10,
             "odds_draw": 3.30, "odds_away": 3.50, "source_company": "BookA",
             "source_label": "BookA", "timing": "opening", "period": "full_match"},
            {"market": "asian_handicap", "line": -0.5, "odds_home": 1.95,
             "odds_away": 1.95, "source_company": "BookA", "source_label": "BookA",
             "timing": "live", "raw_line": -0.5, "direction_verified": True,
             "source_row": ["BookA", "-0.5", "1.95", "1.95"]},
        ],
        "historical_results": [
            {"historical_event_id": "old-1", "competition": "ENG_PL",
             "match_date": "2026-12-10", "home_team": "Arsenal",
             "away_team": "Everton", "home_goals": 2, "away_goals": 0,
             "result_1x2": "home", "total_result": "under", "btts_result": "no",
             "asian_handicap_line": -1.0, "asian_handicap_result": "win",
             "source_company": "BookA", "source_row": ["old-1", "2-0"]},
        ],
    }
    db = str(tmp_path / "football.sqlite")
    result = archive_football_snapshot(
        payload, database_path=db, raw_page_content="<html>football</html>"
    )
    store = FootballDatasetStore(db)
    assert result["status"] == "ARCHIVED"
    assert result["market_observations_saved"] == 2
    assert result["historical_results_saved"] == 1
    markets = store.export_market_observations()
    assert {x["timing"] for x in markets} == {"opening", "live"}
    assert markets[1]["direction_verified"] == 1
    history = store.export_historical_results()
    assert history[0]["result_1x2"] == "home"
    assert history[0]["total_goals"] == 2
