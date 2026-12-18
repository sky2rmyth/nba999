import pytest
from app.decision import evaluate_two_sides, evaluate_spread, evaluate_total


def test_no_bet_when_no_edge():
    r=evaluate_two_sides(.5,.5,1.91,1.91)
    assert r["decision"]=="NO_BET"


def test_two_sides_are_evaluated_without_fixed_bias():
    r=evaluate_two_sides(.62,.38,1.8,2.1,min_edge=.01,min_ev=0)
    assert r["decision"]=="A"
    assert len(r["sides"])==2


def test_push_probability_accounted_for():
    r=evaluate_two_sides(.46,.46,1.91,1.91,push_probability=.08)
    assert r["decision"]=="NO_BET"


def test_rejects_incoherent_probabilities():
    with pytest.raises(ValueError):
        evaluate_two_sides(.7,.4,1.9,1.9)
