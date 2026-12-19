"""NBA V11 research candidates. Not imported by the V10 production pipeline.

All evaluators use chronological holdouts. Features must be available before tip-off.
"""
from __future__ import annotations
import math
from typing import Any
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def elo_expected_score(home_rating: float, away_rating: float, home_advantage: float = 65.0) -> float:
    """Bradley-Terry/Elo home-win probability."""
    exponent = (away_rating - (home_rating + home_advantage)) / 400.0
    return 1.0 / (1.0 + 10.0 ** exponent)


def elo_update(home_rating: float, away_rating: float, home_score: float, away_score: float,
               k_factor: float = 20.0, home_advantage: float = 65.0) -> tuple[float, float]:
    """Margin-aware Elo update; call only after the game is final."""
    if k_factor <= 0:
        raise ValueError("k_factor must be positive")
    expected = elo_expected_score(home_rating, away_rating, home_advantage)
    actual = 1.0 if home_score > away_score else 0.0 if home_score < away_score else 0.5
    margin = abs(float(home_score) - float(away_score))
    multiplier = math.log1p(margin) * (2.2 / (2.2 + 0.001 * abs(home_rating - away_rating)))
    change = k_factor * multiplier * (actual - expected)
    return home_rating + change, away_rating - change


def four_factors(box: dict[str, float]) -> dict[str, float]:
    """Dean Oliver-style team factors from a completed box score."""
    required = ("fgm", "fg3m", "fga", "fta", "tov", "orb", "opp_drb")
    missing = [key for key in required if box.get(key) is None]
    if missing:
        raise ValueError("missing four-factor fields: " + ", ".join(missing))
    fgm, fg3m, fga, fta, tov, orb, opp_drb = (float(box[k]) for k in required)
    if fga <= 0 or min(fgm, fg3m, fta, tov, orb, opp_drb) < 0 or fg3m > fgm:
        raise ValueError("invalid box-score counts")
    denominator = fga + 0.44 * fta + tov
    if denominator <= 0:
        raise ValueError("invalid turnover denominator")
    return {
        "efg_pct": (fgm + 0.5 * fg3m) / fga,
        "tov_pct": tov / denominator,
        "orb_pct": orb / (orb + opp_drb) if orb + opp_drb else 0.0,
        "ft_rate": fta / fga,
    }


def pregame_four_factor_average(rows: list[dict[str, Any]], team: str, as_of: str) -> dict[str, float]:
    """Average only completed team box scores strictly before as_of."""
    from datetime import datetime
    cutoff = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    eligible = []
    for row in rows:
        if row.get("team") != team:
            continue
        when = datetime.fromisoformat(str(row["event_time"]).replace("Z", "+00:00"))
        if when.tzinfo is None and cutoff.tzinfo is not None:
            when = when.replace(tzinfo=cutoff.tzinfo)
        if when >= cutoff:
            continue
        eligible.append(four_factors(row))
    if not eligible:
        raise ValueError("no pregame box-score history for team")
    return {key: float(np.mean([x[key] for x in eligible])) for key in eligible[0]}


def fit_rapm(lineup_features: np.ndarray, adjusted_net_points: np.ndarray, alpha: float = 100.0):
    """Ridge RAPM candidate; requires real stint-level player-on-court features."""
    x = np.asarray(lineup_features, dtype=float)
    y = np.asarray(adjusted_net_points, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0] or x.shape[1] < 1:
        raise ValueError("RAPM requires an NxP lineup matrix and N adjusted outcomes")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or alpha <= 0:
        raise ValueError("RAPM inputs must be finite and alpha positive")
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(x, y)
    return model


def compare_score_regressors(x, y_home, y_away, train_end: int) -> dict[str, Any]:
    """Compare candidates on one untouched final holdout plus three forward folds."""
    x = np.asarray(x, dtype=float)
    targets = {"home": np.asarray(y_home, dtype=float), "away": np.asarray(y_away, dtype=float)}
    if x.ndim != 2 or not np.isfinite(x).all() or not 30 <= train_end < len(x):
        raise ValueError("invalid features or chronological split")
    if any(y.ndim != 1 or len(y) != len(x) or not np.isfinite(y).all() for y in targets.values()):
        raise ValueError("target arrays must be finite and aligned")
    factories = {
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "extra_trees": lambda: ExtraTreesRegressor(n_estimators=80, min_samples_leaf=5, max_features=0.9, random_state=42, n_jobs=-1),
        "random_forest": lambda: RandomForestRegressor(n_estimators=80, min_samples_leaf=5, max_features=0.9, random_state=42, n_jobs=-1),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=2.0, random_state=42),
    }
    report = {}
    predictions = {}
    for name, factory in factories.items():
        report[name] = {}
        predictions[name] = {}
        for side, y in targets.items():
            model = factory()
            model.fit(x[:train_end], y[:train_end])
            pred = model.predict(x[train_end:])
            predictions[name][side] = pred
            report[name][side] = {
                "mae": float(np.mean(np.abs(y[train_end:] - pred))),
                "rmse": float(np.sqrt(np.mean((y[train_end:] - pred) ** 2))),
                "n_train": int(train_end), "n_test": int(len(y) - train_end),
            }
    folds = []
    n = len(x)
    for fold_id, (train_fraction, test_end_fraction) in enumerate(((0.50,0.60),(0.60,0.70),(0.70,0.80)), start=1):
        cut, end = int(n*train_fraction), int(n*test_end_fraction)
        if cut < 30 or end <= cut:
            continue
        fold = {"fold":fold_id,"train_end_index":cut,"test_end_index":end,"models":{}}
        for name, factory in factories.items():
            fold["models"][name] = {}
            for side, y in targets.items():
                model=factory()
                model.fit(x[:cut],y[:cut])
                pred=model.predict(x[cut:end])
                fold["models"][name][side]={
                    "mae":float(mean_absolute_error(y[cut:end],pred)),
                    "rmse":float(mean_squared_error(y[cut:end],pred)**0.5),
                    "n_train":cut,"n_test":end-cut,
                }
        folds.append(fold)
    paired = {}
    rng = np.random.default_rng(20261219)
    baseline_name = "hist_gradient_boosting"
    for name in factories:
        if name == baseline_name:
            continue
        paired[name] = {}
        for side,y in targets.items():
            actual=y[train_end:]
            delta=np.abs(predictions[name][side]-actual)-np.abs(predictions[baseline_name][side]-actual)
            if len(delta):
                samples=rng.integers(0,len(delta),size=(1000,len(delta)))
                means=delta[samples].mean(axis=1)
                paired[name][side]={
                    "mean_mae_delta_vs_hist_gradient_boosting":float(delta.mean()),
                    "bootstrap_95_ci":[float(np.quantile(means,0.025)),float(np.quantile(means,0.975))],
                    "interpretation":"negative favors candidate; positive favors HistGradientBoosting",
                }
    return {"protocol":"chronological_holdout_plus_three_expanding_forward_folds",
            "results":report,"forward_folds":folds,
            "paired_bootstrap_final_holdout":paired,
            "promotion_rule":"candidate must improve both score MAE and RMSE consistently across forward folds and paired uncertainty; score metrics alone do not validate spread/total betting."}
def build_pregame_score_examples(games, include_elo: bool = False):
    """Create rolling pregame features; identical timestamps are batch-isolated.

    When requested, append pregame Elo ratings and Bradley-Terry home-win probability.
    Same-time game Elo changes are applied simultaneously after all forecasts.
    """
    from collections import defaultdict, deque
    from datetime import datetime, timezone
    history = defaultdict(lambda: deque(maxlen=10))
    last = {}
    ratings = defaultdict(lambda: 1500.0)
    grouped = defaultdict(list)
    for game in games:
        when = game.get("datetime") or game.get("date")
        if not when:
            continue
        dt = datetime.fromisoformat(str(when).replace("Z","+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        grouped[dt].append(game)
    x_rows, home_targets, away_targets, dates = [], [], [], []
    for dt in sorted(grouped):
        batch = grouped[dt]
        pending = []
        for game in batch:
            home = _team_key(game.get("home_team"))
            away = _team_key(game.get("visitor_team") or game.get("away_team"))
            if not home or not away or home == away:
                continue
            if game.get("home_team_score") is None or game.get("visitor_team_score") is None:
                continue
            def form(team):
                rows = list(history[team])
                if len(rows) < 5:
                    return None
                recent5, recent10 = rows[-5:], rows[-10:]
                rest = (dt.date() - last[team].date()).days if team in last else 7
                return {
                    "pf5": float(np.mean([r["pf"] for r in recent5])),
                    "pa5": float(np.mean([r["pa"] for r in recent5])),
                    "pf10": float(np.mean([r["pf"] for r in recent10])),
                    "pa10": float(np.mean([r["pa"] for r in recent10])),
                    "win10": float(np.mean([r["win"] for r in recent10])),
                    "rest": float(min(max(rest,0),7)),
                    "games": float(len(rows)),
                }
            hf, af = form(home), form(away)
            hs, aws = float(game["home_team_score"]), float(game["visitor_team_score"])
            if hf and af:
                values = [hf["pf5"],hf["pa5"],hf["pf10"],hf["pa10"],hf["win10"],hf["rest"],hf["games"],
                          af["pf5"],af["pa5"],af["pf10"],af["pa10"],af["win10"],af["rest"],af["games"],
                          hf["pf5"]-af["pf5"],hf["pa5"]-af["pa5"],hf["win10"]-af["win10"]]
                if include_elo:
                    values.extend([ratings[home],ratings[away],
                                   elo_expected_score(ratings[home],ratings[away],65)])
                pending.append((values,hs,aws))
            pending.append((None,home,away,hs,aws))
        for item in pending:
            if item[0] is not None:
                values,hs,aws=item
                x_rows.append(values); home_targets.append(hs); away_targets.append(aws); dates.append(dt.isoformat())
        # Compute simultaneous Elo deltas from ratings known before this timestamp.
        rating_deltas = defaultdict(float)
        for item in pending:
            if item[0] is None:
                _,home,away,hs,aws=item
                new_home,new_away=elo_update(ratings[home],ratings[away],hs,aws,
                                             k_factor=20,home_advantage=65)
                rating_deltas[home]+=new_home-ratings[home]
                rating_deltas[away]+=new_away-ratings[away]
        for team,delta in rating_deltas.items():
            ratings[team]+=delta
        for item in pending:
            if item[0] is None:
                _,home,away,hs,aws=item
                history[home].append({"pf":hs,"pa":aws,"win":float(hs>aws)})
                history[away].append({"pf":aws,"pa":hs,"win":float(aws>hs)})
                last[home]=dt; last[away]=dt
    return np.asarray(x_rows,dtype=float),np.asarray(home_targets,dtype=float),np.asarray(away_targets,dtype=float),dates


def _team_key(value):
    if isinstance(value, dict):
        return str(value.get("full_name") or value.get("name") or value.get("abbreviation") or value.get("id") or "")
    return str(value or "")


def build_live_score_features(games, home_team: str, away_team: str, event_time: str,
                              home_advantage: float = 65):
    """Build the exact 20-column V11 feature vector strictly before tip-off."""
    from collections import defaultdict, deque
    from datetime import datetime, timezone
    target = datetime.fromisoformat(str(event_time).replace("Z","+00:00"))
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    history = defaultdict(lambda: deque(maxlen=10))
    last = {}
    ratings = defaultdict(lambda: 1500.0)
    grouped = defaultdict(list)
    excluded_future = 0
    for game in games:
        status = str(game.get("status","")).strip().lower()
        if status and status not in {"final","completed","complete","finished"}:
            continue
        raw_time = game.get("datetime") or game.get("date")
        if not raw_time:
            continue
        dt = datetime.fromisoformat(str(raw_time).replace("Z","+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if dt >= target:
            excluded_future += 1
            continue
        home, away = _team_key(game.get("home_team")), _team_key(game.get("visitor_team") or game.get("away_team"))
        hs, aws = game.get("home_team_score"), game.get("visitor_team_score")
        if not home or not away or home == away or hs is None or aws is None:
            continue
        grouped[dt].append((home,away,float(hs),float(aws)))
    for dt in sorted(grouped):
        batch = grouped[dt]
        deltas = defaultdict(float)
        for home,away,hs,aws in batch:
            new_home,new_away=elo_update(ratings[home],ratings[away],hs,aws,
                                         k_factor=20,home_advantage=home_advantage)
            deltas[home]+=new_home-ratings[home]
            deltas[away]+=new_away-ratings[away]
        for team,delta in deltas.items():
            ratings[team]+=delta
        for home,away,hs,aws in batch:
            history[home].append({"pf":hs,"pa":aws,"win":float(hs>aws)})
            history[away].append({"pf":aws,"pa":hs,"win":float(aws>hs)})
            last[home]=dt; last[away]=dt
    def form(team):
        rows=list(history[team])
        if len(rows)<5:
            raise ValueError(f"team {team} needs at least five completed pregame matches")
        recent5,recent10=rows[-5:],rows[-10:]
        rest=(target.date()-last[team].date()).days if team in last else 7
        return [float(np.mean([r["pf"] for r in recent5])),
                float(np.mean([r["pa"] for r in recent5])),
                float(np.mean([r["pf"] for r in recent10])),
                float(np.mean([r["pa"] for r in recent10])),
                float(np.mean([r["win"] for r in recent10])),
                float(min(max(rest,0),7)),float(len(rows))]
    hf,af=form(home_team),form(away_team)
    values=hf+af+[hf[0]-af[0],hf[1]-af[1],hf[4]-af[4],
                  ratings[home_team],ratings[away_team],
                  elo_expected_score(ratings[home_team],ratings[away_team],home_advantage)]
    return np.asarray([values],dtype=float),{
        "home_history_games":len(history[home_team]),"away_history_games":len(history[away_team]),
        "excluded_future_games":excluded_future,"as_of":target.isoformat(),
        "feature_count":len(values),"elo_home_rating":float(ratings[home_team]),
        "elo_away_rating":float(ratings[away_team]),
    }


def fit_v11_ridge_score_models(x, home_y, away_y, alpha: float = 10):
    """Fit standardized Ridge score models and retain chronological paired residuals."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x=np.asarray(x,dtype=float)
    hy=np.asarray(home_y,dtype=float); ay=np.asarray(away_y,dtype=float)
    if x.ndim!=2 or x.shape[1]!=20 or len(x)!=len(hy) or len(x)!=len(ay) or not np.isfinite(x).all():
        raise ValueError("V11 Ridge requires aligned finite 20-column pregame features")
    if not np.isfinite(hy).all() or not np.isfinite(ay).all():
        raise ValueError("score targets must be finite")
    cut=int(len(x)*0.8)
    if cut<100 or len(x)-cut<30:
        raise ValueError("insufficient history for V11 Ridge validation")
    def model():
        return make_pipeline(StandardScaler(),Ridge(alpha=alpha))
    hv=model().fit(x[:cut],hy[:cut]); av=model().fit(x[:cut],ay[:cut])
    hr=hy[cut:]-hv.predict(x[cut:]); ar=ay[cut:]-av.predict(x[cut:])
    hstd=float(max(np.std(hr,ddof=1),5.0)); astd=float(max(np.std(ar,ddof=1),5.0))
    corr=float(np.corrcoef(hr,ar)[0,1]) if np.std(hr)>1e-9 and np.std(ar)>1e-9 else 0.0
    if not np.isfinite(corr): corr=0.0
    corr=float(np.clip(corr,-0.8,0.8))
    hf=model().fit(x,hy); af=model().fit(x,ay)
    metrics={"model_family":"standardized_ridge","alpha":alpha,"feature_count":20,
             "training_samples":cut,"validation_samples":len(x)-cut,
             "home_score_mae":float(np.mean(np.abs(hr))),
             "away_score_mae":float(np.mean(np.abs(ar))),
             "home_score_rmse":float(np.sqrt(np.mean(hr**2))),
             "away_score_rmse":float(np.sqrt(np.mean(ar**2))),
             "residual_correlation":corr}
    return hf,af,hstd,astd,corr,metrics,np.column_stack([hr,ar])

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
                "mae": float(mean_absolute_error(y[train_end:], pred)),
                "rmse": float(mean_squared_error(y[train_end:], pred) ** 0.5),
            }
            report["candidates"].setdefault("ridge_50_" + name + "_50", {})[side] = {
                "mae": float(np.mean(np.abs(y[train_end:] - blend))),
                "rmse": float(np.sqrt(np.mean((y[train_end:] - blend) ** 2))),
            }
    return report
