"""Fit football team attack/defence strengths from pre-kickoff results only."""
from __future__ import annotations
from datetime import datetime
from statistics import mean
from typing import Any
from .score_model import TeamProfile


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def fit_football_history(games: list[dict[str, Any]], as_of: str,
                         min_team_games: int = 5) -> dict[str, Any]:
    if min_team_games < 1:
        raise ValueError("min_team_games must be positive")
    cutoff = _dt(as_of)
    rows, seen = [], set()
    for g in games:
        required=("event_time","home_team","away_team","home_score","away_score")
        missing=[k for k in required if g.get(k) is None]
        if missing:
            raise ValueError("historical football game missing fields: "+", ".join(missing))
        if str(g.get("sport","football")).lower() not in {"football","soccer"}:
            raise ValueError("football fitter rejects non-football rows")
        if g["home_team"]==g["away_team"]:
            raise ValueError("home and away teams must differ")
        if _dt(g["event_time"]) >= cutoff:
            continue
        event_id=str(g.get("event_id") or
                     f'{g["event_time"]}|{g["home_team"]}|{g["away_team"]}')
        if event_id in seen:
            raise ValueError("duplicate historical football event: "+event_id)
        seen.add(event_id)
        hs, aws=float(g["home_score"]), float(g["away_score"])
        if min(hs,aws)<0 or hs%1 or aws%1:
            raise ValueError("football goals must be non-negative whole numbers")
        rows.append((g["home_team"],g["away_team"],hs,aws))
    if not rows:
        raise ValueError("no pre-kickoff football results available")
    home_avg=mean(x[2] for x in rows)
    away_avg=mean(x[3] for x in rows)
    if min(home_avg,away_avg)<=0:
        raise ValueError("league home and away goal averages must be positive")
    stats={}
    for home,away,hs,aws in rows:
        h=stats.setdefault(home,{"gf":[],"ga":[]})
        a=stats.setdefault(away,{"gf":[],"ga":[]})
        h["gf"].append(hs); h["ga"].append(aws)
        a["gf"].append(aws); a["ga"].append(hs)
    profiles={}
    for team,x in stats.items():
        n=min(len(x["gf"]),len(x["ga"]))
        if n<min_team_games: continue
        profiles[team]=TeamProfile(
            team=team,
            attack_strength=(mean(x["gf"])/((home_avg+away_avg)/2)),
            defense_strength=(mean(x["ga"])/((home_avg+away_avg)/2)),
            attack_games=len(x["gf"]),defense_games=len(x["ga"]))
    if len(profiles)<2:
        raise ValueError("fewer than two teams meet min_team_games")
    return {"profiles":profiles,"league_home_goals":home_avg,
            "league_away_goals":away_avg,"historical_game_count":len(rows),
            "excluded_future_games":len(games)-len(rows),"as_of":as_of}
