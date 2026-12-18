"""Two-sided, vig-aware decision policy with push and split-stake support."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    market: str
    side: str
    model_probability: float
    market_probability: float
    edge: float
    expected_value_per_unit: float
    recommendation: bool
    reason: str


def expected_value_per_unit(probability: float, decimal_odds: float) -> float:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if decimal_odds <= 1.0:
        raise ValueError("decimal_odds must be greater than 1.0")
    return probability * (decimal_odds - 1.0) - (1.0 - probability)


def evaluate_side(
    market: str,
    side: str,
    model_probability: float,
    market_probability: float,
    decimal_odds: float,
    min_edge: float = 0.025,
    min_ev: float = 0.02,
) -> Decision:
    if not 0.0 <= model_probability <= 1.0:
        raise ValueError("model_probability must be between 0 and 1")
    if not 0.0 <= market_probability <= 1.0:
        raise ValueError("market_probability must be between 0 and 1")
    edge = model_probability - market_probability
    ev = expected_value_per_unit(model_probability, decimal_odds)
    eligible = edge >= min_edge and ev >= min_ev
    reason = "edge_and_ev_pass" if eligible else "insufficient_edge_or_ev"
    return Decision(market, side, model_probability, market_probability, edge, ev, eligible, reason)


def evaluate_two_sides(
    market: str,
    label_a: str,
    label_b: str,
    win_a: float,
    win_b: float,
    push_probability: float,
    odds_a: float,
    odds_b: float,
    min_edge: float = 0.025,
    min_ev: float = 0.02,
) -> dict:
    """Evaluate full-stake win/push/loss fractions, including quarter lines.

    win_a/win_b are stake-weighted win fractions. For quarter lines a single
    simulated result can contribute 0.5 win + 0.5 push (or loss + push).
    """
    values = (win_a, win_b, push_probability)
    if any(not 0 <= x <= 1 for x in values):
        raise ValueError("settlement fractions must be in [0,1]")
    if abs(win_a + win_b + push_probability - 1.0) > 1e-6:
        raise ValueError("two-sided win fractions and shared push fraction must sum to one")
    if odds_a <= 1 or odds_b <= 1:
        raise ValueError("decimal odds must be greater than 1")
    raw_a, raw_b = 1 / odds_a, 1 / odds_b
    fair_a, fair_b = raw_a / (raw_a + raw_b), raw_b / (raw_a + raw_b)
    non_push = 1 - push_probability
    if non_push <= 0:
        return {"decision": "NO_BET", "reason": "all simulated stake is push",
                "sides": []}
    loss_a, loss_b = 1 - win_a - push_probability, 1 - win_b - push_probability
    sides = []
    for label, win, loss, price, fair in (
        (label_a, win_a, loss_a, odds_a, fair_a),
        (label_b, win_b, loss_b, odds_b, fair_b),
    ):
        conditional = win / non_push
        edge = conditional - fair
        ev = win * (price - 1) - loss
        sides.append({
            "selection": label, "probability": win,
            "push_probability": push_probability, "loss_probability": loss,
            "conditional_probability": conditional, "odds": price,
            "fair_market_probability": fair, "edge": edge,
            "expected_value": ev,
            "recommendation": edge >= min_edge and ev >= min_ev,
        })
    eligible = [s for s in sides if s["recommendation"]]
    chosen = max(eligible, key=lambda s: (s["expected_value"], s["edge"])) if eligible else None
    return {
        "decision": chosen["selection"] if chosen else "NO_BET",
        "reason": "edge_and_ev_pass" if chosen else "insufficient_edge_or_ev",
        "sides": sides,
    }


def choose_best(candidates: list[Decision]) -> Decision | None:
    """Choose highest positive EV candidate; return None when all candidates fail."""
    eligible = [c for c in candidates if c.recommendation]
    if not eligible:
        return None
    return max(eligible, key=lambda c: (c.expected_value_per_unit, c.edge))
