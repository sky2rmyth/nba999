import pytest
from app.page_snapshot import SnapshotError, normalize_favorite_handicap, validate_page_snapshot


def sample():
    return {"snapshot_id":"cba-snap-1","sport":"cba","competition":"CBA",
            "event_id":"cba-game-1","event_time":"2026-12-20T19:35:00+08:00",
            "home_team":"广东","away_team":"浙江",
            "markets":[{"market":"spread","line":-4.5,"direction_verified":True,
                        "home_odds":1.91,"away_odds":1.91,
                        "source_label":"主让4.5","timing":"live"},
                       {"market":"total","line":185.5,"over_odds":1.90,
                        "under_odds":1.92,"timing":"opening"}]}


def test_cba_snapshot_and_market_timing():
    s=validate_page_snapshot(sample())
    assert s.sport=="cba"
    assert s.markets[1].timing=="opening"
    assert s.markets[0].direction_verified is True


def test_spread_direction_defaults_to_unverified():
    d=sample()
    del d["markets"][0]["direction_verified"]
    s=validate_page_snapshot(d)
    assert s.markets[0].direction_verified is False


def test_invalid_direction_flag_rejected():
    d=sample()
    d["markets"][0]["direction_verified"]="yes"
    with pytest.raises(SnapshotError):
        validate_page_snapshot(d)


def test_nba_rejected():
    d=sample(); d["sport"]="nba"
    with pytest.raises(SnapshotError):
        validate_page_snapshot(d)


def test_handicap_sign_contract():
    assert normalize_favorite_handicap("广东","浙江","广东",4.5)==-4.5
    assert normalize_favorite_handicap("广东","浙江","浙江",4.5)==4.5


def test_unknown_favorite_rejected():
    with pytest.raises(SnapshotError):
        normalize_favorite_handicap("广东","浙江","辽宁",3.5)


def test_missing_identity_rejected():
    d=sample(); del d["home_team"]
    with pytest.raises(SnapshotError):
        validate_page_snapshot(d)
