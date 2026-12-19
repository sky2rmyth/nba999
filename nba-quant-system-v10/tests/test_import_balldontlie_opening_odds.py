import json

from scripts.import_balldontlie_opening_odds import (
    american_to_decimal,
    import_opening_odds,
    normalize_odds_record,
)


def game():
    return {
        "game_id": 123, "date": "2026-01-10T00:00:00+00:00",
        "home_team": "Home", "away_team": "Away",
        "home_score": 110, "away_score": 105, "season": 2025,
    }


def odds():
    return {
        "game_id": 123, "vendor": "fanduel", "opened_at": "2026-01-09T18:00:00Z",
        "spread_home_value": "-4.5", "spread_home_odds": -110,
        "spread_away_value": "4.5", "spread_away_odds": -110,
        "total_value": "220.5", "total_over_odds": -105, "total_under_odds": -115,
        "moneyline_home_odds": -180, "moneyline_away_odds": 155,
    }


def test_american_to_decimal_handles_positive_and_negative_prices():
    assert round(american_to_decimal(-110), 4) == 1.9091
    assert round(american_to_decimal(150), 4) == 2.5
    assert american_to_decimal(None) is None


def test_normalize_opening_odds_joins_final_scores_and_market_lines():
    snapshot, rows = normalize_odds_record(odds(), {"123": game()})
    assert snapshot["event_id"] == "123"
    observations = [x for x in rows if x.get("_record_type") != "historical_result"]
    result = next(x for x in rows if x.get("_record_type") == "historical_result")
    assert {x["market"] for x in observations} == {"spread", "total", "moneyline"}
    assert next(x for x in observations if x["market"] == "spread")["line"] == -4.5
    assert result["home_cover_result"] == "win"
    assert result["total_result"] == "under"
    assert result["moneyline_result"] == "HOME"
    assert result["source_company"] == "fanduel"


def test_import_writes_idempotent_market_ledger(tmp_path, monkeypatch):
    games_path = tmp_path / "games.jsonl"
    games_path.write_text(json.dumps(game()) + "\n", encoding="utf-8")

    class Response:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"data": [odds()], "meta": {"next_cursor": None}}

    class Session:
        def __init__(self): self.headers = {}
        def get(self, *args, **kwargs): return Response()

    data_dir = tmp_path / "data"
    first = import_opening_odds(games_path=games_path, data_dir=data_dir,
                                api_key="test-key", session=Session())
    second = import_opening_odds(games_path=games_path, data_dir=data_dir,
                                 api_key="test-key", session=Session())
    assert first["snapshots_added"] == 1
    assert first["observations_added"] == 3
    assert first["historical_results_added"] == 1
    assert second["snapshots_added"] == 0
    assert second["observations_added"] == 0
    assert second["historical_results_added"] == 0
