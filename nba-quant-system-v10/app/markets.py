"""Canonical NBA market contracts and settlement.

Spread contract: home_spread is the handicap added to the home team's score.
Example: home_spread=-4.5 means the home team gives 4.5 points.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Outcome(str, Enum):
    WIN = "win"
    LOSS = "loss"
    PUSH = "push"


@dataclass(frozen=True)
class MarketProbabilities:
    home: float
    away: float


def _valid_probability(p: float) -> bool:
    return 0.0 <= p <= 1.0


def remove_vig_two_way(home_odds: float, away_odds: float) -> MarketProbabilities:
    """Convert decimal odds to normalized two-way implied probabilities."""
    if home_odds <= 1.0 or away_odds <= 1.0:
        raise ValueError("Decimal odds must be greater than 1.0")
    h, a = 1.0 / home_odds, 1.0 / away_odds
    total = h + a
    return MarketProbabilities(home=h / total, away=a / total)


def settle_spread(home_score: int, away_score: int, home_spread: float, side: str) -> Outcome:
    """Settle an ATS pick under the canonical home-handicap convention."""
    adjusted_home = home_score + home_spread
    if adjusted_home == away_score:
        return Outcome.PUSH
    home_covers = adjusted_home > away_score
    if side.lower() == "home":
        return Outcome.WIN if home_covers else Outcome.LOSS
    if side.lower() == "away":
        return Outcome.WIN if not home_covers else Outcome.LOSS
    raise ValueError("side must be 'home' or 'away'")


def settle_total(home_score: int, away_score: int, total_line: float, side: str) -> Outcome:
    total = home_score + away_score
    if total == total_line:
        return Outcome.PUSH
    over = total > total_line
    if side.lower() == "over":
        return Outcome.WIN if over else Outcome.LOSS
    if side.lower() == "under":
        return Outcome.WIN if not over else Outcome.LOSS
    raise ValueError("side must be 'over' or 'under'")
