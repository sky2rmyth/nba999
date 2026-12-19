"""Football V11 candidates: time-decayed strengths and bivariate Poisson.

This module is experimental and is not wired into the V10 prediction pipeline.
"""
from __future__ import annotations
from datetime import datetime
from math import exp, factorial
from typing import Any


def _dt(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return result


def fit_time_weighted_strengths(games: list[dict[str, Any]], as_of: str,
                                half_life_days: float = 180.0,
                                min_team_games: int = 5) -> dict[str, Any]:
    """Fit recency-weighted attack/defence strengths using strictly pre-match games."""
    if half_life_days <= 0 or min_team_games < 1:
        raise ValueError("half-life and minimum sample must be positive")
    cutoff = _dt(as_of)
    rows = []
    seen = set()
    for game in games:
        required = ("event_time","home_team","away_team","home_score","away_score")
        missing = [key for key in required if game.get(key) is None]
        if missing:
            raise ValueError("missing football history fields: " + ", ".join(missing))
        if str(game.get("sport","football")).lower() not in {"football","soccer"}:
            raise ValueError("football fitter rejects non-football rows")
        when = _dt(str(game["event_time"]))
        if when >= cutoff:
            continue
        event_id = str(game.get("event_id") or f'{game["event_time"]}|{game["home_team"]}|{game["away_team"]}')
        if event_id in seen:
            raise ValueError("duplicate football event")
        seen.add(event_id)
        hs, aws = float(game["home_score"]), float(game["away_score"])
        if min(hs,aws) < 0 or hs % 1 or aws % 1:
            raise ValueError("football goals must be non-negative integers")
        age_days = max(0.0, (cutoff - when).total_seconds() / 86400.0)
        weight = 2.0 ** (-age_days / half_life_days)
        rows.append((game["home_team"],game["away_team"],hs,aws,weight))
    if not rows:
        raise ValueError("no pre-kickoff football matches")
    weighted_home = sum(x[2]*x[4] for x in rows) / sum(x[4] for x in rows)
    weighted_away = sum(x[3]*x[4] for x in rows) / sum(x[4] for x in rows)
    if min(weighted_home, weighted_away) <= 0:
        raise ValueError("weighted league goal rates must be positive")
    team = {}
    for home, away, hs, aws, weight in rows:
        for name, gf, ga in ((home,hs,aws),(away,aws,hs)):
            entry = team.setdefault(name, {"gf":0.0,"ga":0.0,"weight":0.0,"games":0})
            entry["gf"] += gf*weight
            entry["ga"] += ga*weight
            entry["weight"] += weight
            entry["games"] += 1
    profiles = {}
    league_avg = (weighted_home + weighted_away) / 2.0
    for name, entry in team.items():
        if entry["games"] < min_team_games:
            continue
        profiles[name] = {
            "attack_strength": (entry["gf"] / entry["weight"]) / league_avg,
            "defense_strength": (entry["ga"] / entry["weight"]) / league_avg,
            "games": entry["games"], "effective_weight": entry["weight"],
        }
    if len(profiles) < 2:
        raise ValueError("fewer than two teams meet minimum history")
    return {"profiles":profiles,"league_home_goals":weighted_home,
            "league_away_goals":weighted_away,"historical_game_count":len(rows),
            "as_of":as_of,"half_life_days":half_life_days,
            "excluded_future_games":len(games)-len(rows)}


def dynamic_goal_rates(home: str, away: str, fitted: dict[str, Any],
                       shrinkage_games: float = 8.0, home_advantage: float = 1.0) -> tuple[float,float]:
    if home == away or shrinkage_games <= 0 or home_advantage <= 0:
        raise ValueError("invalid teams or shrinkage/home advantage")
    profiles = fitted["profiles"]
    if home not in profiles or away not in profiles:
        raise ValueError("team profile unavailable")
    def shrink(value: float, games: int) -> float:
        return 1.0 + (value - 1.0) * games / (games + shrinkage_games)
    h, a = profiles[home], profiles[away]
    lh = fitted["league_home_goals"] * shrink(h["attack_strength"],h["games"]) * shrink(a["defense_strength"],a["games"]) * home_advantage
    la = fitted["league_away_goals"] * shrink(a["attack_strength"],a["games"]) * shrink(h["defense_strength"],h["games"]) / home_advantage
    return max(lh,1e-6), max(la,1e-6)


def bivariate_poisson_matrix(lambda_home: float, lambda_away: float,
                             shared_lambda: float = 0.0, max_goals: int = 12) -> list[list[float]]:
    """Joint score matrix with a shared Poisson component; marginals retain target means."""
    if min(lambda_home,lambda_away) <= 0 or shared_lambda < 0 or shared_lambda >= min(lambda_home,lambda_away):
        raise ValueError("shared component must be non-negative and smaller than both goal rates")
    if not 6 <= max_goals <= 20:
        raise ValueError("max_goals must be between 6 and 20")
    lh, la = lambda_home-shared_lambda, lambda_away-shared_lambda
    def pois(k: int, rate: float) -> float:
        return exp(-rate) * rate**k / factorial(k)
    shared = [pois(k,shared_lambda) for k in range(max_goals+1)]
    hp = [pois(k,lh) for k in range(max_goals+1)]
    ap = [pois(k,la) for k in range(max_goals+1)]
    matrix = []
    for i in range(max_goals+1):
        row = []
        for j in range(max_goals+1):
            row.append(sum(shared[k]*hp[i-k]*ap[j-k] for k in range(min(i,j)+1)))
        matrix.append(row)
    total = sum(map(sum,matrix))
    return [[value/total for value in row] for row in matrix]


def score_matrix_metrics(matrix: list[list[float]]) -> dict[str,float]:
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("score matrix must be non-empty and square")
    total = sum(map(sum,matrix))
    if total <= 0:
        raise ValueError("score matrix has no probability mass")
    home = draw = away = 0.0
    for i,row in enumerate(matrix):
        for j,p in enumerate(row):
            if i > j: home += p
            elif i == j: draw += p
            else: away += p
    return {"home_win":home/total,"draw":draw/total,"away_win":away/total}


def _unused():
    return None
