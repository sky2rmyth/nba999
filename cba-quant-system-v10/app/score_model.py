"""CBA-specific transparent score baseline; parameters are explicit, never NBA defaults."""
from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TeamProfile:
    team: str
    pace: float
    offensive_rating: float
    defensive_rating: float
    pace_games: int
    offense_games: int
    defense_games: int


@dataclass(frozen=True)
class ScoreParameters:
    expected_home_score: float
    expected_away_score: float
    home_score_std: float
    away_score_std: float
    score_correlation: float
    projected_pace: float


def _check_profile(p: TeamProfile) -> None:
    if not p.team.strip():
        raise ValueError("team name is required")
    if p.pace <= 0 or not 50 <= p.pace <= 130:
        raise ValueError("pace must be a plausible CBA possessions-per-game estimate")
    if not 50 <= p.offensive_rating <= 160:
        raise ValueError("offensive_rating must be points per 100 possessions")
    if not 50 <= p.defensive_rating <= 160:
        raise ValueError("defensive_rating must be points allowed per 100 possessions")
    if min(p.pace_games, p.offense_games, p.defense_games) < 1:
        raise ValueError("sample counts must be positive")


def estimate_score_parameters(
    home: TeamProfile,
    away: TeamProfile,
    league_pace: float,
    league_offensive_rating: float,
    home_court_points: float,
    pace_blend: float = 0.5,
    rating_blend: float = 0.5,
    residual_std: float = 10.5,
    score_correlation: float = 0.08,
) -> ScoreParameters:
    """Estimate points from CBA pace and offense-vs-opponent-defense ratings.

    Ratings are per 100 possessions. This is a transparent baseline, not a trained
    model. Shrinkage weights and league baselines must be fitted on historical CBA
    games before production probability claims are made.
    """
    _check_profile(home)
    _check_profile(away)
    if not 50 <= league_pace <= 130:
        raise ValueError("league_pace outside plausible range")
    if not 50 <= league_offensive_rating <= 160:
        raise ValueError("league_offensive_rating outside plausible range")
    if not 0 <= pace_blend <= 1 or not 0 <= rating_blend <= 1:
        raise ValueError("blend weights must be in [0,1]")
    if residual_std <= 0 or not -0.8 <= score_correlation <= 0.8:
        raise ValueError("invalid residual uncertainty parameters")

    pace = pace_blend * ((home.pace + away.pace) / 2) + (1 - pace_blend) * league_pace
    home_eff = rating_blend * ((home.offensive_rating + away.defensive_rating) / 2) + (1-rating_blend) * league_offensive_rating
    away_eff = rating_blend * ((away.offensive_rating + home.defensive_rating) / 2) + (1-rating_blend) * league_offensive_rating
    home_mean = pace * home_eff / 100 + home_court_points / 2
    away_mean = pace * away_eff / 100 - home_court_points / 2
    # Uncertainty shrinks only with actual sample counts; this is an explicit baseline.
    h_n = min(home.pace_games, home.offense_games, away.defense_games)
    a_n = min(away.pace_games, away.offense_games, home.defense_games)
    h_std = residual_std * math.sqrt(1 + 8 / h_n)
    a_std = residual_std * math.sqrt(1 + 8 / a_n)
    return ScoreParameters(home_mean, away_mean, h_std, a_std, score_correlation, pace)
