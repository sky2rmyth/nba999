"""Normalize player/team box scores and lineup stints for NBA V11 research.

This module contains no network calls. Raw source payloads remain local; only
validated, timestamped rows are admitted to pregame feature builders.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any
import numpy as np


ALIASES = {
    "fgm": ("fgm", "fieldGoalsMade", "FGM"),
    "fg3m": ("fg3m", "threePointersMade", "FG3M"),
    "fga": ("fga", "fieldGoalsAttempted", "FGA"),
    "fta": ("fta", "freeThrowsAttempted", "FTA"),
    "tov": ("tov", "turnovers", "TOV"),
    "orb": ("orb", "reboundsOffensive", "offensiveRebounds", "OREB"),
    "drb": ("drb", "reboundsDefensive", "defensiveRebounds", "DREB"),
}


def _first(row: dict[str, Any], keys: tuple[str, ...]) -> float:
    for key in keys:
        if row.get(key) not in (None, ""):
            return float(row[key])
    raise ValueError("missing box-score field; expected one of " + ", ".join(keys))


def normalize_team_pair(game: dict[str, Any], sport: str = "nba") -> list[dict[str, Any]]:
    """Normalize home/away team box-score counts and compute true four factors."""
    if str(game.get("sport", sport)).lower() != sport:
        raise ValueError("sport mismatch in box-score payload")
    required = ("event_id", "event_time", "home_team", "away_team", "home_box", "away_box")
    missing = [k for k in required if game.get(k) is None]
    if missing:
        raise ValueError("missing game fields: " + ", ".join(missing))
    h, a = game["home_box"], game["away_box"]
    home_opp_drb = _first(a, ALIASES["drb"])
    away_opp_drb = _first(h, ALIASES["drb"])
    output = []
    for side, team, opponent, box, opp_drb in (
        ("home", game["home_team"], game["away_team"], h, home_opp_drb),
        ("away", game["away_team"], game["home_team"], a, away_opp_drb),
    ):
        row = {
            "sport": sport, "event_id": str(game["event_id"]),
            "event_time": str(game["event_time"]), "team": str(team),
            "opponent": str(opponent), "side": side,
        }
        for key in ("fgm", "fg3m", "fga", "fta", "tov", "orb", "drb"):
            row[key] = _first(box, ALIASES[key])
        row["opp_drb"] = opp_drb
        from .v11_research import four_factors
        row.update(four_factors(row))
        row["possessions_estimate"] = row["fga"] + 0.44 * row["fta"] + row["tov"] - row["orb"]
        if row["possessions_estimate"] <= 0:
            raise ValueError("invalid possession estimate from box-score counts")
        output.append(row)
    return output


def build_rapm_design_matrix(stints: list[dict[str, Any]]):
    """Build signed player-on-court matrix (+1 home, -1 away) from real stints."""
    players = sorted({
        str(pid)
        for stint in stints
        for pid in list(stint.get("home_lineup", [])) + list(stint.get("away_lineup", []))
    })
    if not players:
        raise ValueError("RAPM requires player IDs from lineup stints")
    index = {pid: i for i, pid in enumerate(players)}
    x = np.zeros((len(stints), len(players)), dtype=float)
    y = np.zeros(len(stints), dtype=float)
    weights = np.zeros(len(stints), dtype=float)
    for i, stint in enumerate(stints):
        home = [str(x) for x in stint.get("home_lineup", [])]
        away = [str(x) for x in stint.get("away_lineup", [])]
        if len(home) != 5 or len(away) != 5 or len(set(home + away)) != 10:
            raise ValueError("each RAPM stint must contain ten distinct players")
        poss = float(stint.get("possessions", stint.get("n_pos", 0)))
        hp, ap = float(stint["home_points"]), float(stint["away_points"])
        if poss <= 0 or min(hp, ap) < 0:
            raise ValueError("RAPM stints require positive possessions and non-negative points")
        for pid in home:
            x[i, index[pid]] = 1.0
        for pid in away:
            x[i, index[pid]] = -1.0
        y[i] = (hp - ap) / poss * 100.0
        weights[i] = poss
    return x, y, weights, players


def fit_weighted_rapm(stints: list[dict[str, Any]], alpha: float = 100.0):
    """Possession-weighted Ridge RAPM; returns model and auditable player ordering."""
    from sklearn.linear_model import Ridge
    if alpha <= 0:
        raise ValueError("RAPM alpha must be positive")
    x, y, weights, players = build_rapm_design_matrix(stints)
    root_w = np.sqrt(weights)
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(x * root_w[:, None], y * root_w)
    return {
        "model": model, "player_ids": players,
        "stint_count": int(len(stints)), "player_count": int(len(players)),
        "total_possessions": float(weights.sum()), "alpha": float(alpha),
        "target": "home_minus_away_points_per_100_possessions",
    }


def aggregate_player_minutes(player_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate actual minutes by stable player ID; excludes DNP/zero-minute rows."""
    minutes = defaultdict(float)
    for row in player_rows:
        pid = row.get("personId", row.get("player_id", row.get("PLAYER_ID")))
        value = row.get("minutes", row.get("min", row.get("MIN")))
        if pid is None or value in (None, "", "00:00"):
            continue
        if isinstance(value, str) and ":" in value:
            mm, ss = value.split(":", 1)
            mins = float(mm) + float(ss) / 60.0
        else:
            mins = float(value)
        if mins < 0:
            raise ValueError("player minutes cannot be negative")
        minutes[str(pid)] += mins
    return dict(minutes)

def rolling_four_factor_vector(rows: list[dict[str, Any]], home_team: str, away_team: str,
                               as_of: str, window: int = 10, min_games: int = 5):
    """Return leakage-safe home/away rolling four-factor features for one fixture."""
    from datetime import datetime, timezone
    cutoff = datetime.fromisoformat(as_of.replace("Z","+00:00"))
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    if window < min_games or min_games < 1:
        raise ValueError("window must be at least min_games")
    history = {home_team: [], away_team: []}
    for row in rows:
        if row.get("sport","nba") != "nba":
            raise ValueError("NBA four-factor builder rejects non-NBA rows")
        team = row.get("team")
        if team not in history:
            continue
        dt = datetime.fromisoformat(str(row["event_time"]).replace("Z","+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if dt >= cutoff:
            continue
        history[team].append((dt,row))
    features=[]
    audit={}
    for team in (home_team,away_team):
        eligible=sorted(history[team],key=lambda x:x[0])[-window:]
        if len(eligible)<min_games:
            raise ValueError(f"insufficient pregame four-factor rows for {team}: {len(eligible)}")
        values=[]
        for key in ("efg_pct","tov_pct","orb_pct","ft_rate"):
            vals=[float(row[key]) for _,row in eligible]
            values.append(float(np.mean(vals)))
        features.extend(values)
        audit[team]={"games":len(eligible),"last_event_time":eligible[-1][0].isoformat()}
    return np.asarray(features,dtype=float),{"feature_count":8,"home":audit[home_team],"away":audit[away_team],
        "as_of":cutoff.isoformat(),"excluded_same_time_or_future":sum(
            1 for row in rows if row.get("team") in history and
            datetime.fromisoformat(str(row["event_time"]).replace("Z","+00:00")) >= cutoff)}
