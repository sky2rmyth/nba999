"""Two-sided, vig-aware decision policy. No directional preference is encoded."""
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
        raise ValueError("decimal_odds must be greater than 1")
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


def choose_best(candidates: list[Decision]) -> Decision | None:
    """Choose highest positive EV candidate; return None when all candidates fail."""
    eligible = [c for c in candidates if c.recommendation]
    if not eligible:
        return None
    return max(eligible, key=lambda c: (c.expected_value_per_unit, c.edge))
