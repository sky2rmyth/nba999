"""Direct empirical spread/total probabilities from correlated score simulations."""
from __future__ import annotations

import hashlib
import numpy as np


def simulate_markets(
    event_id: str,
    model_version: str,
    expected_home_score: float,
    expected_away_score: float,
    home_score_std: float,
    away_score_std: float,
    home_spread: float,
    total_line: float,
    correlation: float = 0.10,
    n_simulations: int = 200_000,
) -> dict[str, float | int]:
    """Return empirical probabilities using one coherent simulated score sample.

    Sign convention: home_spread is added to the home score; a negative value
    means the home team is giving points. Model score means/variances must be
    produced by the independently trained score model, not anchored to odds.
    """
    if n_simulations < 10_000:
        raise ValueError("n_simulations must be at least 10,000")
    if home_score_std <= 0 or away_score_std <= 0:
        raise ValueError("score standard deviations must be positive")
    if not -0.95 <= correlation <= 0.95:
        raise ValueError("correlation must be between -0.95 and 0.95")

    seed_text = f"{event_id}|{model_version}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "big")
    cov = [
        [home_score_std ** 2, correlation * home_score_std * away_score_std],
        [correlation * home_score_std * away_score_std, away_score_std ** 2],
    ]
    rng = np.random.default_rng(seed)
    scores = rng.multivariate_normal(
        [expected_home_score, expected_away_score], cov, size=n_simulations
    )
    scores = np.maximum(np.rint(scores), 0)
    home, away = scores[:, 0], scores[:, 1]
    adjusted_home = home + home_spread
    totals = home + away

    spread_push = adjusted_home == away
    total_push = totals == total_line
    spread_decisions = ~spread_push
    total_decisions = ~total_push

    return {
        "simulation_count": int(n_simulations),
        "expected_home_score": float(home.mean()),
        "expected_away_score": float(away.mean()),
        "expected_total": float(totals.mean()),
        "expected_margin": float((home - away).mean()),
        "home_cover_probability": float(np.mean(adjusted_home > away)),
        "away_cover_probability": float(np.mean(adjusted_home < away)),
        "spread_push_probability": float(np.mean(spread_push)),
        "over_probability": float(np.mean(totals > total_line)),
        "under_probability": float(np.mean(totals < total_line)),
        "total_push_probability": float(np.mean(total_push)),
        "home_cover_probability_ex_push": float(np.mean(adjusted_home[spread_decisions] > away[spread_decisions])) if np.any(spread_decisions) else 0.0,
        "over_probability_ex_push": float(np.mean(totals[total_decisions] > total_line)) if np.any(total_decisions) else 0.0,
    }
