import pytest

from app.history import fit_cba_history


def history():
    rows = []
    for day in range(1, 7):
        rows.append({
            "sport": "cba", "event_id": f"g{day}",
            "event_time": f"2026-12-{day:02d}T12:00:00+08:00",
            "home_team": "广东", "away_team": "浙江",
            "home_score": 100 + day, "away_score": 95,
            "home_possessions": 90, "away_possessions": 92,
        })
    return rows


def test_history_uses_only_games_before_target_and_builds_profiles():
    result = fit_cba_history(history(), "2026-12-06T12:00:00+08:00", min_team_games=4)
    assert result["historical_game_count"] == 5
    assert result["excluded_future_games"] == 1
    assert set(result["profiles"]) == {"广东", "浙江"}
    assert result["profiles"]["广东"].offense_games == 5


def test_future_games_are_not_used():
    result = fit_cba_history(history(), "2026-12-03T12:00:00+08:00", min_team_games=2)
    assert result["historical_game_count"] == 2
    assert result["excluded_future_games"] == 4


def test_missing_possessions_are_not_imputed():
    rows = history()
    del rows[0]["home_possessions"]
    with pytest.raises(ValueError, match="missing fields"):
        fit_cba_history(rows, "2026-12-07T12:00:00+08:00")


def test_duplicate_games_rejected():
    rows = history()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="duplicate"):
        fit_cba_history(rows, "2026-12-07T12:00:00+08:00")


def test_non_cba_rows_rejected():
    rows = history()
    rows[0]["sport"] = "nba"
    with pytest.raises(ValueError, match="non-CBA"):
        fit_cba_history(rows, "2026-12-07T12:00:00+08:00")
