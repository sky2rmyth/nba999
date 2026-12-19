from datetime import datetime, timezone
import pytest

from app.hoopsapi_cba_collector import is_archived, parse_time, validate_game_list


def test_parse_time_normalizes_utc():
    value = parse_time("2026-12-19T12:00:00Z")
    assert value == datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)


def test_parse_time_rejects_bad_input():
    assert parse_time("not-a-date") is None
    assert parse_time(None) is None


def test_validate_game_list_keeps_only_valid_identified_games():
    payload = {
        "games": [
            {"game_id": 101, "competition": "CBA", "start_time": "2026-12-20T11:00:00Z",
             "home": "Team A", "away": "Team B"},
            {"game_id": None, "start_time": "2026-12-20T11:00:00Z"},
            {"game_id": 102, "start_time": "invalid"},
            "not-an-object",
        ]
    }
    rows = validate_game_list(payload)
    assert len(rows) == 1
    assert rows[0]["game_id"] == 101
    assert rows[0]["competition"] == "CBA"
    assert rows[0]["archived"] is False


def test_validate_game_list_rejects_unexpected_schema():
    with pytest.raises(ValueError):
        validate_game_list({"events": []})


def test_archive_status_must_be_explicit():
    assert is_archived({"status": "archived"}) is True
    assert is_archived({"status": "upcoming"}) is False
    assert is_archived({"status": "finished"}) is False
