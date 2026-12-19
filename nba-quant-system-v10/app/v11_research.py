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
    """Chronological score-model bake-off; never shuffles observations."""
    x = np.asarray(x, dtype=float)
    targets = {"home": np.asarray(y_home, dtype=float), "away": np.asarray(y_away, dtype=float)}
    if x.ndim != 2 or not np.isfinite(x).all() or not 30 <= train_end < len(x):
        raise ValueError("invalid features or chronological split")
    if any(y.ndim != 1 or len(y) != len(x) or not np.isfinite(y).all() for y in targets.values()):
        raise ValueError("target arrays must be finite and aligned")
    factories = {
        "ridge": lambda: Ridge(alpha=10.0),
        "extra_trees": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.9, random_state=42, n_jobs=1),
        "random_forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.9, random_state=42, n_jobs=1),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=2.0, random_state=42),
    }
    report = {}
    for name, factory in factories.items():
        report[name] = {}
        for side, y in targets.items():
            model = factory()
            model.fit(x[:train_end], y[:train_end])
            pred = model.predict(x[train_end:])
            report[name][side] = {
                "mae": float(mean_absolute_error(y[train_end:], pred)),
                "rmse": float(mean_squared_error(y[train_end:], pred) ** 0.5),
                "n_train": int(train_end), "n_test": int(len(y) - train_end),
            }
    return {"protocol": "chronological_holdout_no_shuffle", "results": report,
            "promotion_rule": "candidate must improve both score MAE and RMSE on repeated forward folds; score metrics alone do not validate spread/total betting."}
