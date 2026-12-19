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

def compare_optional_boosters(x, y_home, y_away, train_end: int) -> dict[str, Any]:
    """Chronological optional XGBoost/LightGBM comparison and 50:50 Ridge blends.

    Optional packages are never silently required. Missing packages are reported;
    candidate metrics are holdout-only and are not a promotion decision.
    """
    import importlib.util
    import numpy as np
    x = np.asarray(x, dtype=float)
    yh, ya = np.asarray(y_home, dtype=float), np.asarray(y_away, dtype=float)
    if x.ndim != 2 or len(x) != len(yh) or len(x) != len(ya):
        raise ValueError("optional booster features and targets must align")
    if not 30 <= train_end < len(x) or not np.isfinite(x).all():
        raise ValueError("invalid chronological split or non-finite features")
    factories = {}
    unavailable = {}
    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBRegressor
        factories["xgboost"] = lambda: XGBRegressor(
            n_estimators=250, max_depth=3, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=5.0,
            objective="reg:squarederror", random_state=42, n_jobs=1,
        )
    else:
        unavailable["xgboost"] = "optional package not installed"
    if importlib.util.find_spec("lightgbm") is not None:
        from lightgbm import LGBMRegressor
        factories["lightgbm"] = lambda: LGBMRegressor(
            n_estimators=250, num_leaves=15, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=5.0,
            random_state=42, n_jobs=1, verbosity=-1,
        )
    else:
        unavailable["lightgbm"] = "optional package not installed"
    targets = {"home": yh, "away": ya}
    report = {"protocol": "chronological_holdout_only_optional_candidate_check",
              "train_rows": int(train_end), "test_rows": int(len(x)-train_end),
              "candidates": {}, "unavailable": unavailable,
              "promotion_status": "NOT_PROMOTED_REQUIRES_REPEATED_FORWARD_FOLDS_AND_MARKET_CALIBRATION"}
    for side, y in targets.items():
        x_train = x[:train_end]
        mean = x_train.mean(axis=0)
        scale = x_train.std(axis=0)
        scale[scale < 1e-12] = 1.0
        z_train = (x_train - mean) / scale
        z_test = (x[train_end:] - mean) / scale
        design_train = np.column_stack([np.ones(len(z_train)), z_train])
        design_test = np.column_stack([np.ones(len(z_test)), z_test])
        penalty = np.eye(design_train.shape[1]) * 10.0
        penalty[0, 0] = 0.0
        ridge_coef = np.linalg.solve(design_train.T @ design_train + penalty,
                                     design_train.T @ y[:train_end])
        ridge_pred = design_test @ ridge_coef
        report["candidates"].setdefault("ridge_reference", {})[side] = {
            "mae": float(np.mean(np.abs(y[train_end:] - ridge_pred))),
            "rmse": float(np.sqrt(np.mean((y[train_end:] - ridge_pred) ** 2))),
        }
        for name, factory in factories.items():
            model = factory()
            model.fit(x[:train_end], y[:train_end])
            pred = model.predict(x[train_end:])
            blend = 0.5 * ridge_pred + 0.5 * pred
            report["candidates"].setdefault(name, {})[side] = {
                "mae": float(np.mean(np.abs(y[train_end:] - pred))),
                "rmse": float(np.sqrt(np.mean((y[train_end:] - pred) ** 2))),
            }
            report["candidates"].setdefault("ridge_50_" + name + "_50", {})[side] = {
                "mae": float(np.mean(np.abs(y[train_end:] - blend))),
                "rmse": float(np.sqrt(np.mean((y[train_end:] - blend) ** 2))),
            }
    return report

def build_goal_regression_examples(games: list[dict[str, Any]]):
    """Build leakage-safe football goal-regression features with competition-local form/Elo."""
    from collections import defaultdict, deque
    import numpy as np
    grouped = defaultdict(list)
    for game in games:
        when = _dt(str(game["event_time"]))
        grouped[(str(game.get("competition_id","unknown")), when.date())].append((when,game))
    history = defaultdict(lambda: deque(maxlen=10))
    ratings = defaultdict(lambda: 1500.0)
    x_rows=[]; home_y=[]; away_y=[]; dates=[]
    for (competition, day) in sorted(grouped,key=lambda x:(x[0],x[1])):
        batch=sorted(grouped[(competition,day)],key=lambda x:(x[0],str(x[1].get("event_id",""))))
        pending=[]
        for when,game in batch:
            home=str(game["home_team"]); away=str(game["away_team"])
            hk=(competition,home); ak=(competition,away)
            hh=list(history[hk]); ah=list(history[ak])
            hs=float(game["home_score"]); aws=float(game["away_score"])
            if len(hh)>=5 and len(ah)>=5:
                def form(rows):
                    last5=rows[-5:]; last10=rows[-10:]
                    return [float(np.mean([r["gf"] for r in last5])),
                            float(np.mean([r["ga"] for r in last5])),
                            float(np.mean([r["win"] for r in last5])),
                            float(np.mean([r["gf"] for r in last10])),
                            float(np.mean([r["ga"] for r in last10])),
                            float(np.mean([r["win"] for r in last10])),
                            float(len(rows))]
                hf,af=form(hh),form(ah)
                rh,ra=ratings[hk],ratings[ak]
                p=1.0/(1.0+10.0**(-((rh+65.0)-ra)/400.0))
                values=hf+af+[hf[0]-af[0],hf[1]-af[1],hf[2]-af[2],rh,ra,p]
                pending.append((values,hs,aws))
            pending.append((None,competition,home,away,hs,aws))
        for item in pending:
            if item[0] is not None:
                values,hs,aws=item
                x_rows.append(values);home_y.append(hs);away_y.append(aws);dates.append(str(day))
        deltas=defaultdict(float)
        for item in pending:
            if item[0] is None:
                _,comp,home,away,hs,aws=item
                hk=(comp,home);ak=(comp,away)
                expected=1.0/(1.0+10.0**(-((ratings[hk]+65.0)-ratings[ak])/400.0))
                actual=1.0 if hs>aws else (0.5 if hs==aws else 0.0)
                margin=min(abs(hs-aws),4.0)
                change=20.0*(1.0+0.1*margin)*(actual-expected)
                deltas[hk]+=change;deltas[ak]-=change
                history[hk].append({"gf":hs,"ga":aws,"win":float(hs>aws)})
                history[ak].append({"gf":aws,"ga":hs,"win":float(aws>hs)})
        for team,delta in deltas.items():
            ratings[team]+=delta
    if not x_rows:
        raise ValueError("not enough football history to build goal regression examples")
    return np.asarray(x_rows,float),np.asarray(home_y,float),np.asarray(away_y,float),dates
