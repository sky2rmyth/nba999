import pytest
from app.import_cba_player_boxscores import normalize


def row(player_id="p1"):
    return {"game_id":"100105799","event_time":"2026-01-01T19:35:00+08:00",
            "team":"广东","player_id":player_id,"player_name":"Player",
            "minutes_seconds":"1650","points":"22","fgm":"8","fg3m":"2","fga":"15",
            "fta":"5","orb":"2","drb":"6","tov":"3","assists":"4","steals":"1",
            "blocks":"0","plus_minus":"7","source_url":"https://example.com/game/1",
            "source_license":"CC BY 4.0","rights_verified":"yes"}


def test_cba_player_boxscore_preserves_real_counts_and_calculates_efficiency():
    got=normalize([row()])[0]
    assert got["minutes_seconds"]==1650
    assert got["efg_pct"]==pytest.approx(9/15)
    assert got["ts_pct"]==pytest.approx(22/(2*(15+0.44*5)))
    assert got["training_eligible"] is True


def test_cba_player_boxscore_does_not_invent_missing_optional_fields():
    data=row();data["plus_minus"]=""
    got=normalize([data])[0]
    assert got["plus_minus"] is None


def test_cba_player_boxscore_rejects_duplicate_player_and_missing_required_stats():
    with pytest.raises(ValueError,match="duplicate"):
        normalize([row(),row()])
    data=row();data["fga"]=""
    with pytest.raises(ValueError,match="fga"):
        normalize([data])
