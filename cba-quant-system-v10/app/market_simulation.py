"""CBA-specific Monte Carlo engine for full-game spread and totals markets."""
from __future__ import annotations
import hashlib
import numpy as np
from .score_model import ScoreParameters


def stable_seed(event_id: str, model_version: str, explicit_seed: int | None = None) -> int:
    if explicit_seed is not None:
        return int(explicit_seed)
    raw = f"CBA|{event_id}|{model_version}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**32)


def simulate_markets(event_id: str, model_version: str, params: ScoreParameters,
                     home_spread: float, total_line: float,
                     n_simulations: int = 200_000,
                     seed: int | None = None) -> dict[str, float | int]:
    if n_simulations < 10_000:
        raise ValueError("n_simulations must be at least 10,000")
    if params.home_score_std <= 0 or params.away_score_std <= 0:
        raise ValueError("score standard deviations must be positive")
    if not -0.8 <= params.score_correlation <= 0.8:
        raise ValueError("invalid score correlation")
    actual_seed = stable_seed(event_id, model_version, seed)
    covariance = [[params.home_score_std**2,
                   params.score_correlation*params.home_score_std*params.away_score_std],
                  [params.score_correlation*params.home_score_std*params.away_score_std,
                   params.away_score_std**2]]
    rng = np.random.default_rng(actual_seed)
    sampled = rng.multivariate_normal(
        [params.expected_home_score, params.expected_away_score],
        covariance, size=n_simulations)
    scores = np.maximum(np.rint(sampled), 0)
    home, away = scores[:, 0], scores[:, 1]
    margin_adjusted = home + home_spread - away
    total = home + away
    spread_push = margin_adjusted == 0
    total_push = total == total_line
    spread_valid = ~spread_push
    total_valid = ~total_push
    return {
        "simulation_count": int(n_simulations), "random_seed": int(actual_seed),
        "expected_home_score": float(home.mean()),
        "expected_away_score": float(away.mean()),
        "expected_total": float(total.mean()),
        "expected_margin": float((home-away).mean()),
        "home_cover_probability": float(np.mean(margin_adjusted > 0)),
        "away_cover_probability": float(np.mean(margin_adjusted < 0)),
        "spread_push_probability": float(np.mean(spread_push)),
        "home_cover_probability_ex_push": float(np.mean(margin_adjusted[spread_valid] > 0)) if spread_valid.any() else 0.0,
        "over_probability": float(np.mean(total > total_line)),
        "under_probability": float(np.mean(total < total_line)),
        "total_push_probability": float(np.mean(total_push)),
        "over_probability_ex_push": float(np.mean(total[total_valid] > total_line)) if total_valid.any() else 0.0,
        "under_probability_ex_push": float(np.mean(total[total_valid] < total_line)) if total_valid.any() else 0.0,
    }
