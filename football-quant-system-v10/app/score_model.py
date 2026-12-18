"""Football expected-goals model with transparent shrinkage."""
from __future__ import annotations
from dataclasses import dataclass
from math import exp, log


@dataclass(frozen=True)
class TeamProfile:
    team: str
    attack_strength: float
    defense_strength: float
    attack_games: int
    defense_games: int


@dataclass(frozen=True)
class GoalParameters:
    home_lambda: float
    away_lambda: float
    rho: float
    max_goals: int
    league_home_goals: float
    league_away_goals: float


def estimate_goal_parameters(
    home: TeamProfile, away: TeamProfile, *,
    league_home_goals: float, league_away_goals: float,
    home_advantage: float = 1.08, shrinkage_games: float = 8.0,
    rho: float = -0.08, max_goals: int = 12,
) -> GoalParameters:
    """Attack/defence strengths are ratios around 1.0, fitted from pre-match data."""
    if home.team == away.team:
        raise ValueError("home and away teams must differ")
    if min(league_home_goals, league_away_goals, home_advantage, shrinkage_games) <= 0:
        raise ValueError("goal rates, home advantage and shrinkage must be positive")
    if min(home.attack_strength, home.defense_strength,
           away.attack_strength, away.defense_strength) <= 0:
        raise ValueError("team strengths must be positive")
    if min(home.attack_games, home.defense_games,
           away.attack_games, away.defense_games) < 0:
        raise ValueError("sample counts cannot be negative")
    if not -0.25 <= rho <= 0.25:
        raise ValueError("Dixon-Coles rho outside safe supported range")
    if max_goals < 6 or max_goals > 20:
        raise ValueError("max_goals must be between 6 and 20")
    def shrink(value: float, games: int) -> float:
        return 1.0 + (value - 1.0) * games / (games + shrinkage_games)
    home_attack = shrink(home.attack_strength, home.attack_games)
    away_defence = shrink(away.defense_strength, away.defense_games)
    away_attack = shrink(away.attack_strength, away.attack_games)
    home_defence = shrink(home.defense_strength, home.defense_games)
    lh = league_home_goals * home_attack * away_defence * home_advantage
    la = league_away_goals * away_attack * home_defence / home_advantage
    if min(lh, la) <= 0:
        raise ValueError("invalid expected goal rates")
    return GoalParameters(lh, la, rho, max_goals, league_home_goals, league_away_goals)
