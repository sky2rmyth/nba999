"""Dixon-Coles corrected score matrix and reproducible Monte Carlo market simulation."""
from __future__ import annotations
import hashlib
import numpy as np
from .score_model import GoalParameters


def _poisson_pmf(k: int, lam: float) -> float:
    # Recurrence avoids factorial overflow for the small football goal grid.
    p = float(np.exp(-lam))
    for i in range(1, k + 1):
        p *= lam / i
    return p


def score_matrix(params: GoalParameters) -> np.ndarray:
    n = params.max_goals
    home = np.array([_poisson_pmf(i, params.home_lambda) for i in range(n+1)])
    away = np.array([_poisson_pmf(i, params.away_lambda) for i in range(n+1)])
    matrix = np.outer(home, away)
    r, lh, la = params.rho, params.home_lambda, params.away_lambda
    matrix[0, 0] *= 1 - lh * la * r
    matrix[0, 1] *= 1 + lh * r
    matrix[1, 0] *= 1 + la * r
    matrix[1, 1] *= 1 - r
    if np.any(matrix < 0) or not np.isfinite(matrix).all() or matrix.sum() <= 0:
        raise ValueError("invalid Dixon-Coles score matrix")
    return matrix / matrix.sum()


def simulate_football(event_id: str, model_version: str, params: GoalParameters,
                      *, n_simulations: int = 200_000,
                      seed: int | None = None) -> dict:
    if n_simulations < 10_000:
        raise ValueError("n_simulations must be at least 10000")
    if seed is None:
        seed = int.from_bytes(hashlib.sha256(
            f"FOOTBALL|{event_id}|{model_version}".encode()).digest()[:4], "big")
    matrix = score_matrix(params)
    rng = np.random.default_rng(seed)
    flat = rng.choice(matrix.size, size=n_simulations, p=matrix.ravel())
    home = flat // matrix.shape[1]
    away = flat % matrix.shape[1]
    margin = home - away
    total = home + away
    home_win = float(np.mean(margin > 0))
    draw = float(np.mean(margin == 0))
    away_win = float(np.mean(margin < 0))
    over25 = float(np.mean(total > 2.5))
    under25 = float(np.mean(total < 2.5))
    btts_yes = float(np.mean((home > 0) & (away > 0)))
    return {
        "simulation_count": n_simulations, "random_seed": seed,
        "expected_home_goals": float(np.mean(home)),
        "expected_away_goals": float(np.mean(away)),
        "expected_total_goals": float(np.mean(total)),
        "home_win_probability": home_win, "draw_probability": draw,
        "away_win_probability": away_win,
        "over_2_5_probability": over25, "under_2_5_probability": under25,
        "btts_yes_probability": btts_yes, "btts_no_probability": 1-btts_yes,
        "score_matrix": matrix.tolist(),
    }


def simulate_football_v11(event_id: str, model_version: str, lambda_home: float,
                          lambda_away: float, *, n_simulations: int = 200_000,
                          shared_fraction: float = 0.05, max_goals: int = 12) -> dict:
    """V11 time-decayed bivariate-Poisson simulation; preserves the matrix for exact line settlement."""
    from .v11_research import bivariate_poisson_matrix
    if n_simulations < 10_000:
        raise ValueError("n_simulations must be at least 10000")
    if not 0 <= shared_fraction < 1:
        raise ValueError("shared_fraction must be in [0, 1)")
    shared = shared_fraction * min(lambda_home, lambda_away)
    matrix = np.asarray(
        bivariate_poisson_matrix(lambda_home, lambda_away, shared_lambda=shared,
                                 max_goals=max_goals), dtype=float
    )
    seed = int.from_bytes(hashlib.sha256(
        f"FOOTBALL|{event_id}|{model_version}|V11".encode("utf-8")
    ).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    flat = rng.choice(matrix.size, size=n_simulations, p=matrix.ravel())
    home = flat // matrix.shape[1]
    away = flat % matrix.shape[1]
    margin, total = home - away, home + away
    home_win = float(np.mean(margin > 0))
    draw = float(np.mean(margin == 0))
    away_win = float(np.mean(margin < 0))
    over25 = float(np.mean(total > 2.5))
    btts = float(np.mean((home > 0) & (away > 0)))
    return {
        "simulation_count": int(n_simulations), "random_seed": int(seed),
        "simulation_method": "V11_time_decayed_bivariate_poisson",
        "expected_home_goals": float(np.mean(home)),
        "expected_away_goals": float(np.mean(away)),
        "expected_total_goals": float(np.mean(total)),
        "home_win_probability": home_win, "draw_probability": draw,
        "away_win_probability": away_win,
        "over_2_5_probability": over25, "under_2_5_probability": 1.0-over25,
        "btts_yes_probability": btts, "btts_no_probability": 1.0-btts,
        "score_matrix": matrix.tolist(),
    }
