import pytest
from app.page_snapshot import (
    SnapshotError, normalize_favorite_handicap, validate_page_snapshot,
)

def sample():
    return {
        "snapshot_id": "snap-1", "sport": "nba", "competition": "NBA",
        "event_id": "game-1", "event_time": "2026-12-18T19:30:00+08:00",
        "home_team": "Home", "away_team": "Away",
        "markets": [
            {"market": "spread", "line": -3.5, "home_odds": 1.91, "away_odds": 1.91},
            {"market": "total", "line": 220.5, "over_odds": 1.90, "under_odds": 1.92},
        ],
    }

def test_favorite_handicap_sign_is_explicit():
    assert normalize_favorite_handicap("Home", "Away", "Home", 4.5) == -4.5
    assert normalize_favorite_handicap("Home", "Away", "Away", 4.5) == 4.5

def test_unknown_favorite_is_rejected():
    with pytest.raises(SnapshotError):
        normalize_favorite_handicap("Home", "Away", "Other", 4.5)

def test_valid_page_snapshot_preserves_markets_and_missing_fields():
    data = sample()
    data["missing_fields"] = ["opening_total"]
    result = validate_page_snapshot(data)
    assert result.sport == "nba"
    assert result.markets[0].line == -3.5
    assert result.missing_fields == ("opening_total",)

def test_missing_event_identity_is_rejected():
    data = sample()
    del data["home_team"]
    with pytest.raises(SnapshotError):
        validate_page_snapshot(data)

def test_bad_decimal_odds_are_rejected():
    data = sample()
    data["markets"][0]["home_odds"] = 1.0
    with pytest.raises(SnapshotError):
        validate_page_snapshot(data)

def test_snapshot_is_not_mutated_by_serialization():
    result = validate_page_snapshot(sample())
    output = result.to_dict()
    assert isinstance(output["markets"], list)
    assert output["snapshot_id"] == "snap-1"
