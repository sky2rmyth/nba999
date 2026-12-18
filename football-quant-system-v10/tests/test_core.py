import pytest
from app.decision import evaluate_1x2, evaluate_asian_handicap, evaluate_total
from app.market_simulation import score_matrix, simulate_football
from app.page_snapshot import SnapshotError, normalize_home_handicap, validate_page_snapshot
from app.score_model import GoalParameters, TeamProfile, estimate_goal_parameters


def params():
    return GoalParameters(1.55, 1.10, -.08, 12, 1.45, 1.15)


def test_football_page_validation_and_direction_contract():
    payload={"snapshot_id":"s1","sport":"football","competition":"EPL",
             "event_id":"e1","event_time":"2026-12-20T20:00:00+08:00",
             "home_team":"Arsenal","away_team":"Chelsea",
             "markets":[{"market":"asian_handicap","line":-.5,
                         "direction_verified":True,"odds_home":1.9,"odds_away":1.9}]}
    snap=validate_page_snapshot(payload)
    assert snap.markets[0].direction_verified
    assert normalize_home_handicap("Arsenal","Chelsea","Arsenal",.5)==-.5
    assert normalize_home_handicap("Arsenal","Chelsea","Chelsea",.5)==.5
    payload["sport"]="nba"
    with pytest.raises(SnapshotError): validate_page_snapshot(payload)


def test_unknown_handicap_favorite_rejected():
    with pytest.raises(SnapshotError):
        normalize_home_handicap("Arsenal","Chelsea","Liverpool",.5)


def test_poisson_parameters_shrink_small_samples():
    home=TeamProfile("H",1.5,.9,5,5)
    away=TeamProfile("A",1.1,1.2,5,5)
    fitted=estimate_goal_parameters(home,away,league_home_goals=1.45,
                                    league_away_goals=1.15)
    assert fitted.home_lambda>0 and fitted.away_lambda>0
    assert fitted.home_lambda < 1.45*1.5*1.2*1.08


def test_dixon_coles_matrix_is_valid_probability():
    matrix=score_matrix(params())
    assert matrix.shape==(13,13)
    assert matrix.min()>=0
    assert matrix.sum()==pytest.approx(1)


def test_simulation_reproducible_and_1x2_coherent():
    a=simulate_football("match-1","F10",params(),n_simulations=20000)
    b=simulate_football("match-1","F10",params(),n_simulations=20000)
    assert a["random_seed"]==b["random_seed"]
    assert a["home_win_probability"]+a["draw_probability"]+a["away_win_probability"]==pytest.approx(1)
    assert a["over_2_5_probability"]+a["under_2_5_probability"]==pytest.approx(1)


def test_two_way_and_three_way_both_sides_are_evaluated():
    sim=simulate_football("match-2","F10",params(),n_simulations=20000)
    one_x_two=evaluate_1x2(sim,2.3,3.2,3.1)
    assert len(one_x_two["sides"])==3
    total=evaluate_total(sim,2.5,1.9,1.9)
    assert {s["selection"] for s in total["sides"]}=={"OVER","UNDER"}
    ah=evaluate_asian_handicap(sim,-.5,1.9,1.9)
    assert {s["selection"] for s in ah["sides"]}=={"HOME","AWAY"}


def test_simulation_minimum_count_enforced():
    with pytest.raises(ValueError):
        simulate_football("e","F10",params(),n_simulations=999)


def test_asian_quarter_total_splits_push_and_win_stakes():
    from app.decision import evaluate_two_way
    sim={"score_matrix":[[0.0,0.0,0.0],[0.0,0.0,0.0],[1.0,0.0,0.0]]}
    result=evaluate_total(sim,2.25,1.9,1.9)
    over=next(x for x in result["sides"] if x["selection"]=="OVER")
    under=next(x for x in result["sides"] if x["selection"]=="UNDER")
    assert over["probability"] == pytest.approx(0.0)
    assert under["probability"] == pytest.approx(.5)
    assert under["push_probability"] == pytest.approx(.5)
    assert under["expected_value"] == pytest.approx(.45)


def test_asian_quarter_handicap_splits_half_win_and_half_push():
    sim={"score_matrix":[[1.0,0.0],[0.0,0.0]]}
    result=evaluate_asian_handicap(sim,-.25,1.9,1.9)
    home=next(x for x in result["sides"] if x["selection"]=="HOME")
    away=next(x for x in result["sides"] if x["selection"]=="AWAY")
    assert home["probability"] == pytest.approx(0.0)
    assert home["push_probability"] == pytest.approx(.5)
    assert home["loss_probability"] == pytest.approx(.5)
    assert away["probability"] == pytest.approx(.5)
    assert away["push_probability"] == pytest.approx(.5)


def test_invalid_non_quarter_asian_line_rejected():
    from app.decision import split_quarter_line
    with pytest.raises(ValueError):
        split_quarter_line(.1)
