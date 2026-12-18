"""Reproducible score-distribution simulation for NBA V10."""
from __future__ import annotations

import hashlib
import numpy as np


def _stable_seed(event_id: str, model_version: str) -> int:
    raw = f"{event_id}|{model_version}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def simulate_scores(
    event_id: str,
    model_version: str,
    expected_home_score: float,
    expected_away_score: float,
    home_score_std: float,
    away_score_std: float,
    correlation: float = 0.10,
    n_simulations: int = 200_000,
) -> dict[str, float | int]:
    """Simulate correlated team scores and return total/margin distribution summaries.

    Inputs must come from a separately validated score model. This function
    does not infer or calibrate those parameters from market lines.
    """
    if n_simulations < 10_000:
        raise ValueError("n_simulations must be at least 10,000")
    if home_score_std <= 0 or away_score_std <= 0:
        raise ValueError("score standard deviations must be positive")
    if not -0.95 <= correlation <= 0.95:
        raise ValueError("correlation must be between -0.95 and 0.95")
    means = np.array([expected_home_score, expected_away_score], dtype=float)
    cov = np.array([
        [home_score_std ** 2, correlation * home_score_std * away_score_std],
        [correlation * home_score_std * away_score_std, away_score_std ** 2],
    ])
    rng = np.random.default_rng(_stable_seed(event_id, model_version))
    scores = rng.multivariate_normal(means, cov, size=n_simulations)
    scores = np.maximum(np.rint(scores), 0)
    home, away = scores[:, 0], scores[:, 1]
    totals, margins = home + away, home - away
    return {
        "simulation_count": int(n_simulations),
        "expected_home_score": float(home.mean()),
        "expected_away_score": float(away.mean()),
        "expected_total": float(totals.mean()),
        "expected_margin": float(margins.mean()),
        "total_std": float(totals.std(ddof=1)),
        "margin_std": float(margins.std(ddof=1)),
    }


def probabilities_from_simulation(
    simulation: dict[str, float | int],
    home_spread: float,
    total_line: float,
) -> dict[str, float]:
    """Analytic normal approximations from simulation summaries are not used here.

    This API is deliberately excluded until the raw simulation samples are
    exposed; probability estimates must be direct empirical frequencies.
    """
    raise NotImplementedError(
        "Return raw samples or calculate empirical probabilities inside simulate_markets; "
        "do not infer cover/total probabilities from means alone."
    )
