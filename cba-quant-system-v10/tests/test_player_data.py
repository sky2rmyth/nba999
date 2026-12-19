import pytest
from app.import_cba_boxscores import normalize


def rows():
    base = {"game_id":"100000001","event_time":"2026-01-01T19:35:00+08:00",
            "fgm":"38","fg3m":"10","fga":"80","fta":"22","tov":"12","orb":"9","drb":"28"}
    home = dict(base, team="广东", opponent="浙江")
    away = dict(base, team="浙江", opponent="广东", fgm="35", fg3m="8", fga="78", drb="30")
    return [home, away]


def test_cba_csv_import_computes_team_four_factors_from_opponent_rebounds():
    got = normalize(rows())
    assert len(got) == 2
    assert got[0]["sport"] == "cba"
    assert got[0]["opp_drb"] == 30
    assert got[0]["efg_pct"] == pytest.approx((38 + 5) / 80)
    assert got[0]["orb_pct"] == pytest.approx(9 / 39)
    assert got[0]["possessions_estimate"] > 0


def test_cba_import_rejects_incomplete_or_duplicate_team_rows():
    with pytest.raises(ValueError):
        normalize(rows()[:1])
    duplicate = rows()
    duplicate[1]["team"] = "广东"
    with pytest.raises(ValueError):
        normalize(duplicate)

def test_cba_rolling_four_factor_vector_excludes_same_time_and_future():
    from app.import_cba_boxscores import rolling_four_factor_vector
    rows=[]
    for day in range(1,7):
        for team in ("广东","浙江"):
            rows.append({"sport":"cba","team":team,"event_time":f"2026-01-{day:02d}T10:00:00+00:00",
                         "efg_pct":0.52,"tov_pct":0.13,"orb_pct":0.24,"ft_rate":0.28})
    x,audit=rolling_four_factor_vector(rows,"广东","浙江","2026-01-06T10:00:00+00:00")
    assert x.shape==(8,)
    assert audit["feature_count"]==8
    assert audit["home"]["games"]==5
    assert audit["home"]["last_event_time"].startswith("2026-01-05")
