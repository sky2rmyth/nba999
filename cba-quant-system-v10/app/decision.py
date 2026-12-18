"""Two-sided CBA market evaluation with vig removal and explicit PASS."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class SideEvaluation:
    selection: str
    probability: float
    conditional_probability: float
    fair_market_probability: float
    edge: float
    expected_value: float
    odds: float


def remove_vig(odds_a: float, odds_b: float) -> tuple[float, float]:
    if odds_a <= 1 or odds_b <= 1:
        raise ValueError("decimal odds must exceed 1")
    a, b = 1/odds_a, 1/odds_b
    return a/(a+b), b/(a+b)


def evaluate_two_sides(prob_a: float, prob_b: float, odds_a: float, odds_b: float,
                       min_edge: float = 0.02, min_ev: float = 0.01,
                       push_probability: float = 0.0) -> dict:
    if not 0 <= prob_a <= 1 or not 0 <= prob_b <= 1:
        raise ValueError("probabilities must be in [0,1]")
    if prob_a + prob_b > 1.000001:
        raise ValueError("two-sided win probabilities cannot sum above one")
    if not 0 <= push_probability < 1:
        raise ValueError("push probability must be in [0,1)")
    if abs(prob_a + prob_b + push_probability - 1) > 0.002:
        raise ValueError("win and push probabilities must sum to one")
    fair_a, fair_b = remove_vig(odds_a, odds_b)
    non_push = 1 - push_probability
    conditional_a, conditional_b = prob_a/non_push, prob_b/non_push
    # EV uses unconditional win/loss probabilities; push returns stake.
    ev_a = prob_a * (odds_a - 1) - prob_b
    ev_b = prob_b * (odds_b - 1) - prob_a
    sides = [
        SideEvaluation("A", prob_a, conditional_a, fair_a,
                       conditional_a-fair_a, ev_a, odds_a),
        SideEvaluation("B", prob_b, conditional_b, fair_b,
                       conditional_b-fair_b, ev_b, odds_b),
    ]
    eligible = [s for s in sides if s.edge >= min_edge and s.expected_value >= min_ev]
    best = max(eligible, key=lambda s: s.expected_value) if eligible else None
    return {
        "sides": [s.__dict__ for s in sides],
        "decision": best.selection if best else "NO_BET",
        "reason": "positive conditional edge and EV thresholds met" if best else "no side clears both edge and EV thresholds",
    }


def evaluate_spread(simulation: dict, home_odds: float, away_odds: float,
                    min_edge: float = 0.02, min_ev: float = 0.01) -> dict:
    return evaluate_two_sides(simulation["home_cover_probability"],
                              simulation["away_cover_probability"], home_odds, away_odds,
                              min_edge, min_ev, simulation["spread_push_probability"])


def evaluate_total(simulation: dict, over_odds: float, under_odds: float,
                   min_edge: float = 0.02, min_ev: float = 0.01) -> dict:
    return evaluate_two_sides(simulation["over_probability"],
                              simulation["under_probability"], over_odds, under_odds,
                              min_edge, min_ev, simulation["total_push_probability"])
