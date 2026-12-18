"""Build CBA team and league baselines from explicitly supplied historical box scores.

Only games strictly before the target event are admitted. Possession counts must be
provided by the data source; this module does not fabricate pace from scores.
"""
from __future__ import annotations

from datetime import datetime
from statistics import mean
from typing import Any

from .score_model import TeamProfile


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def fit_cba_history(
    games: list[dict[str, Any]],
    as_of: str,
    min_team_games: int = 5,
) -> dict[str, Any]:
    """Fit simple team profiles and league priors using pre-event games only.

    Required game fields: event_time, home_team, away_team, home_score, away_score,
    home_possessions, away_possessions. All inputs must be CBA games.
    """
    if min_team_games < 1:
        raise ValueError("min_team_games must be positive")
    cutoff = _time(as_of)
    prior = []
    seen = set()
    for game in games:
        required = ("event_time", "home_team", "away_team", "home_score",
                    "away_score", "home_possessions", "away_possessions")
        missing = [k for k in required if game.get(k) is None]
        if missing:
            raise ValueError("historical CBA game missing fields: " + ", ".join(missing))
        if str(game.get("sport", "cba")).lower() != "cba":
            raise ValueError("CBA history fitter rejects non-CBA rows")
        if game["home_team"] == game["away_team"]:
            raise ValueError("home and away teams must differ")
        event_time = _time(game["event_time"])
        if event_time >= cutoff:
            continue
        event_id = str(game.get("event_id") or
                       f'{game["event_time"]}|{game["home_team"]}|{game["away_team"]}')
        if event_id in seen:
            raise ValueError(f"duplicate historical event: {event_id}")
        seen.add(event_id)
        hp, ap = float(game["home_possessions"]), float(game["away_possessions"])
        hs, aws = float(game["home_score"]), float(game["away_score"])
        if min(hp, ap) <= 0 or min(hs, aws) < 0:
            raise ValueError("scores must be non-negative and possessions positive")
        home_or = hs / hp * 100
        away_or = aws / ap * 100
        prior.append({
            "home_team": game["home_team"], "away_team": game["away_team"],
            "home_pace": (hp + ap) / 2, "away_pace": (hp + ap) / 2,
            "home_or": home_or, "away_or": away_or,
            "home_dr": away_or, "away_dr": home_or,
            "home_margin": hs - aws,
        })
    if not prior:
        raise ValueError("no historical CBA games exist before the target event")

    team_rows: dict[str, dict[str, list[float]]] = {}
    for game in prior:
        for team, pace, offense, defense in (
            (game["home_team"], game["home_pace"], game["home_or"], game["home_dr"]),
            (game["away_team"], game["away_pace"], game["away_or"], game["away_dr"]),
        ):
            row = team_rows.setdefault(team, {"pace": [], "offense": [], "defense": []})
            row["pace"].append(pace)
            row["offense"].append(offense)
            row["defense"].append(defense)
    profiles = {}
    for team, row in team_rows.items():
        counts = min(len(row["pace"]), len(row["offense"]), len(row["defense"]))
        if counts < min_team_games:
            continue
        profiles[team] = TeamProfile(
            team=team, pace=mean(row["pace"]),
            offensive_rating=mean(row["offense"]),
            defensive_rating=mean(row["defense"]),
            pace_games=len(row["pace"]), offense_games=len(row["offense"]),
            defense_games=len(row["defense"]),
        )
    if len(profiles) < 2:
        raise ValueError("insufficient pre-event history: fewer than two teams meet min_team_games")
    team_offense = [x["home_or"] for x in prior] + [x["away_or"] for x in prior]
    return {
        "profiles": profiles,
        "league_pace": mean([x["home_pace"] for x in prior]),
        "league_offensive_rating": mean(team_offense),
        "home_court_points": mean([x["home_margin"] for x in prior]),
        "historical_game_count": len(prior),
        "as_of": as_of,
        "excluded_future_games": len(games) - len(prior),
    }
