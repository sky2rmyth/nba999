"""CBA V11 research candidates; intentionally separate from NBA and football."""
from __future__ import annotations
import math
from typing import Any
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


def elo_expected_score(home_rating: float, away_rating: float, home_advantage: float = 55.0) -> float:
    return 1.0 / (1.0 + 10.0 ** ((away_rating - home_rating - home_advantage) / 400.0))


def elo_update(home_rating: float, away_rating: float, home_score: float, away_score: float,
               k_factor: float = 24.0, home_advantage: float = 55.0) -> tuple[float, float]:
    if k_factor <= 0:
        raise ValueError("k_factor must be positive")
    expected = elo_expected_score(home_rating, away_rating, home_advantage)
    actual = 1.0 if home_score > away_score else 0.0 if home_score < away_score else 0.5
    margin = abs(float(home_score) - float(away_score))
    multiplier = math.log1p(margin) * (2.2 / (2.2 + 0.001 * abs(home_rating - away_rating)))
    change = k_factor * multiplier * (actual - expected)
    return home_rating + change, away_rating - change


def four_factors(box: dict[str, float]) -> dict[str, float]:
    """CBA box-score factors. Do not infer possessions from scores."""
    required = ("fgm", "fg3m", "fga", "fta", "tov", "orb", "opp_drb")
    missing = [key for key in required if box.get(key) is None]
    if missing:
        raise ValueError("missing CBA box-score fields: " + ", ".join(missing))
    fgm, fg3m, fga, fta, tov, orb, opp_drb = (float(box[k]) for k in required)
    if fga <= 0 or min(fgm, fg3m, fta, tov, orb, opp_drb) < 0 or fg3m > fgm:
        raise ValueError("invalid CBA box-score counts")
    denom = fga + 0.44 * fta + tov
    if denom <= 0:
        raise ValueError("invalid turnover denominator")
    return {"efg_pct": (fgm + 0.5 * fg3m) / fga,
            "tov_pct": tov / denom,
            "orb_pct": orb / (orb + opp_drb) if orb + opp_drb else 0.0,
            "ft_rate": fta / fga}


def pregame_four_factor_average(rows: list[dict[str, Any]], team: str, as_of: str) -> dict[str, float]:
    from datetime import datetime
    cutoff = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    eligible = []
    for row in rows:
        if str(row.get("sport", "cba")).lower() != "cba":
            raise ValueError("CBA feature builder rejects non-CBA rows")
        if row.get("team") != team:
            continue
        when = datetime.fromisoformat(str(row["event_time"]).replace("Z", "+00:00"))
        if when.tzinfo is None and cutoff.tzinfo is not None:
            when = when.replace(tzinfo=cutoff.tzinfo)
        if when >= cutoff:
            continue
        eligible.append(four_factors(row))
    if not eligible:
        raise ValueError("no pregame CBA box-score history for team")
    return {key: float(np.mean([x[key] for x in eligible])) for key in eligible[0]}


def compare_score_regressors(x, y_home, y_away, train_end: int) -> dict[str, Any]:
    """CBA-specific chronological benchmark; no cross-sport training."""
    x = np.asarray(x, dtype=float)
    targets = {"home": np.asarray(y_home, dtype=float), "away": np.asarray(y_away, dtype=float)}
    if x.ndim != 2 or not np.isfinite(x).all() or not 30 <= train_end < len(x):
        raise ValueError("invalid features or chronological split")
    if any(y.ndim != 1 or len(y) != len(x) or not np.isfinite(y).all() for y in targets.values()):
        raise ValueError("target arrays must be finite and aligned")
    factories = {
        "ridge": lambda: Ridge(alpha=12.0),
        "extra_trees": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.9, random_state=42, n_jobs=1),
        "random_forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.9, random_state=42, n_jobs=1),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=2.0, random_state=42),
    }
    results = {}
    for name, factory in factories.items():
        results[name] = {}
        for side, y in targets.items():
            model = factory()
            model.fit(x[:train_end], y[:train_end])
            pred = model.predict(x[train_end:])
            results[name][side] = {"mae": float(mean_absolute_error(y[train_end:], pred)),
                                   "rmse": float(mean_squared_error(y[train_end:], pred) ** 0.5),
                                   "n_train": int(train_end), "n_test": int(len(y)-train_end)}
    return {"protocol":"chronological_holdout_no_shuffle","results":results,
            "promotion_rule":"candidate must beat the CBA baseline on repeated forward folds; score MAE is not ATS/total validation."}
