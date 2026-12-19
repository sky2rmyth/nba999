import pytest
from app.score_model import TeamProfile, estimate_score_parameters
from app.market_simulation import simulate_markets


def profiles():
    h=TeamProfile("广东",94,112,105,20,20,20)
    a=TeamProfile("浙江",96,110,108,20,20,20)
    return h,a


def test_cba_score_model_uses_pace_and_ratings():
    h,a=profiles()
    p=estimate_score_parameters(h,a,93,108,3.0)
    assert p.expected_home_score > p.expected_away_score
    assert p.projected_pace > 0
    assert p.home_score_std > 0


def test_cba_simulation_reproducible_and_probabilities_coherent():
    h,a=profiles()
    p=estimate_score_parameters(h,a,93,108,3.0)
    x=simulate_markets("game-1","CBA-V10.1",p,-4.5,190.5,10000,123)
    y=simulate_markets("game-1","CBA-V10.1",p,-4.5,190.5,10000,123)
    assert x==y
    assert abs(x["home_win_probability"] + x["away_win_probability"] - 1) < 1e-12
    assert abs(x["home_cover_probability"]+x["away_cover_probability"]+x["spread_push_probability"]-1)<1e-9
    assert abs(x["over_probability"]+x["under_probability"]+x["total_push_probability"]-1)<1e-9


def test_requires_minimum_simulations():
    h,a=profiles()
    p=estimate_score_parameters(h,a,93,108,3.0)
    with pytest.raises(ValueError):
        simulate_markets("g","CBA-V10.1",p,-2.5,188.5,9999)


def test_rejects_bad_profile():
    h,a=profiles()
    bad=TeamProfile("bad",0,110,105,5,5,5)
    with pytest.raises(ValueError):
        estimate_score_parameters(bad,a,93,108,3.0)
