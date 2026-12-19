import pytest
from app.import_cba_market_history import normalize


def row(market="spread"):
    base={"event_id":"cba-1","event_time":"2026-01-01T19:35:00+08:00",
          "home_team":"广东","away_team":"浙江","market":market,"bookmaker":"BookA",
          "period":"full_game","timing":"closing","source_url":"https://example.com/match/1",
          "source_license":"CC BY 4.0","rights_verified":"yes","home_score":"101","away_score":"96"}
    if market=="spread":
        base.update({"line":"-4.5","line_convention":"home_handicap","home_odds":"1.91","away_odds":"1.91"})
    elif market=="total":
        base.update({"line":"190.5","over_odds":"1.90","under_odds":"1.92"})
    else:
        base.update({"home_odds":"1.65","away_odds":"2.30"})
    return base


def test_cba_historical_market_import_requires_explicit_spread_convention_and_rights():
    got=normalize([row()])[0]
    assert got["line"] == -4.5
    assert got["training_eligible"] is True
    assert got["settlement_available"] is True


def test_cba_market_import_marks_unverified_rights_ineligible():
    data=row("total"); data["rights_verified"]="no"
    got=normalize([data])[0]
    assert got["training_eligible"] is False


def test_cba_market_import_rejects_missing_line_or_ambiguous_spread_sign():
    data=row(); data.pop("line_convention")
    with pytest.raises(ValueError,match="line_convention"):
        normalize([data])
    data=row(); data["line"]=""
    with pytest.raises(ValueError,match="real published line"):
        normalize([data])


def test_cba_market_import_rejects_duplicate_market_snapshots():
    with pytest.raises(ValueError,match="duplicate"):
        normalize([row(),row()])
