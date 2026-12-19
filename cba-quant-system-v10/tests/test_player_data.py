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
