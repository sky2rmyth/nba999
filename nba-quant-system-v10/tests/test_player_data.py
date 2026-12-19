import pytest
from app.player_data import build_rapm_design_matrix, fit_weighted_rapm, normalize_team_pair


def test_normalize_nba_team_boxscores_computes_four_factors():
    game = {
        "sport": "nba", "event_id": "g1", "event_time": "2026-01-01T00:00:00Z",
        "home_team": "A", "away_team": "B",
        "home_box": {"fgm": 40, "fg3m": 12, "fga": 85, "fta": 20, "tov": 12, "orb": 10, "drb": 30},
        "away_box": {"fgm": 38, "fg3m": 9, "fga": 82, "fta": 18, "tov": 14, "orb": 8, "drb": 29},
    }
    rows = normalize_team_pair(game)
    assert len(rows) == 2
    assert rows[0]["efg_pct"] == pytest.approx(0.5411764706)
    assert rows[0]["orb_pct"] == pytest.approx(10 / 39)
    assert rows[0]["opp_drb"] == 29
    assert rows[1]["opp_drb"] == 30


def test_rapm_signed_design_matrix_and_weighted_fit():
    stints = []
    for i in range(12):
        stints.append({
            "home_lineup": ["1","2","3","4","5"],
            "away_lineup": ["6","7","8","9","10"],
            "possessions": 10 + i, "home_points": 12 + i % 3,
            "away_points": 8,
        })
    x, y, weights, players = build_rapm_design_matrix(stints)
    assert x.shape == (12, 10)
    assert set(x[0, :]) == {-1.0, 1.0}
    assert weights[0] == 10
    fitted = fit_weighted_rapm(stints, alpha=10)
    assert fitted["stint_count"] == 12
    assert len(fitted["player_ids"]) == 10
    assert fitted["model"].predict(x[:2]).shape == (2,)


def test_rapm_rejects_bad_stint():
    with pytest.raises(ValueError):
        build_rapm_design_matrix([{"home_lineup":["1"],"away_lineup":["2"],"possessions":0,
                                   "home_points":1,"away_points":0}])


def test_nba_player_minute_aggregation_accepts_mm_ss():
    from app.player_data import aggregate_player_minutes
    got = aggregate_player_minutes([
        {"personId": 1, "minutes": "12:30"},
        {"personId": 1, "minutes": "10:15"},
        {"personId": 2, "minutes": "00:00"},
    ])
    assert got == {"1": 22.75}

def test_rolling_four_factor_vector_excludes_same_time_and_future():
    from app.player_data import rolling_four_factor_vector
    rows=[]
    for day in range(1,7):
        for team in ("A","B"):
            rows.append({"sport":"nba","team":team,"event_time":f"2026-01-{day:02d}T10:00:00+00:00",
                         "efg_pct":0.5+day/100,"tov_pct":0.1,"orb_pct":0.2,"ft_rate":0.25})
    x,audit=rolling_four_factor_vector(rows,"A","B","2026-01-06T10:00:00+00:00")
    assert x.shape==(8,)
    assert audit["home"]["games"]==5
    assert audit["home"]["last_event_time"].startswith("2026-01-05")
    assert audit["excluded_same_time_or_future"]==2

def test_nba_season_discovery_deduplicates_game_ids(monkeypatch):
    import sys
    import types
    from app.acquire_nba_player_data import discover_game_ids

    class Column:
        def dropna(self): return self
        def tolist(self): return ["0022500002", "0022500001", "0022500002"]
    class Frame:
        empty = False
        def __getitem__(self, key): return Column()
    class Dataset:
        def get_data_frame(self): return Frame()
    class Finder:
        def __init__(self, **kwargs):
            assert kwargs["season_nullable"] == "2025-26"
            assert kwargs["season_type_nullable"] == "Regular Season"
            self.league_game_finder_results = Dataset()

    nba_api = types.ModuleType("nba_api")
    nba_stats = types.ModuleType("nba_api.stats")
    endpoints = types.ModuleType("nba_api.stats.endpoints")
    endpoints.LeagueGameFinder = Finder
    nba_stats.endpoints = endpoints
    nba_api.stats = nba_stats
    monkeypatch.setitem(sys.modules, "nba_api", nba_api)
    monkeypatch.setitem(sys.modules, "nba_api.stats", nba_stats)
    monkeypatch.setitem(sys.modules, "nba_api.stats.endpoints", endpoints)
    assert discover_game_ids("2025-26") == ["0022500001", "0022500002"]
