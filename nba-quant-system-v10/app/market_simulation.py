"""Direct empirical spread/total probabilities with quarter-line split settlement."""
from __future__ import annotations

import hashlib
import numpy as np


def split_quarter_line(line: float) -> tuple[float, ...]:
    doubled = round(line * 2)
    if abs(line * 2 - doubled) < 1e-9:
        return (float(line),)
    quarter = round(line * 4)
    if abs(line * 4 - quarter) > 1e-8 or quarter % 2 == 0:
        raise ValueError("line must be an integer, half, or quarter line")
    lower = np.floor(line * 2) / 2
    return float(lower), float(lower + 0.5)


def _stake_fractions(values: np.ndarray, line: float, *, over: bool) -> tuple[float, float, float]:
    parts = split_quarter_line(line)
    win = push = loss = 0.0
    fraction = 1.0 / len(parts)
    for part in parts:
        if over:
            win += float(np.mean(values > part)) * fraction
            push += float(np.mean(values == part)) * fraction
            loss += float(np.mean(values < part)) * fraction
        else:
            win += float(np.mean(values < part)) * fraction
            push += float(np.mean(values == part)) * fraction
            loss += float(np.mean(values > part)) * fraction
    return win, push, loss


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
    residual_pairs: np.ndarray | list[list[float]] | None = None,
) -> dict[str, float | int | list[float] | str]:
    """Use one coherent simulated score sample and full-stake Asian settlements.

    Sign convention: home_spread is added to the home score; negative means
    the home team gives points. Quarter lines split stake equally across halves.
    """
    if n_simulations < 10_000:
        raise ValueError("n_simulations must be at least 10,000")
    if home_score_std <= 0 or away_score_std <= 0:
        raise ValueError("score standard deviations must be positive")
    if not -0.95 <= correlation <= 0.95:
        raise ValueError("correlation must be between -0.95 and 0.95")
    spread_parts = split_quarter_line(home_spread)
    total_parts = split_quarter_line(total_line)
    seed_text = f"{event_id}|{model_version}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:4], "big")
    cov = [
        [home_score_std ** 2, correlation * home_score_std * away_score_std],
        [correlation * home_score_std * away_score_std, away_score_std ** 2],
    ]
    rng = np.random.default_rng(seed)
    if residual_pairs is not None:
        residuals = np.asarray(residual_pairs, dtype=float)
        if residuals.ndim != 2 or residuals.shape[1] != 2 or residuals.shape[0] < 100:
            raise ValueError("residual_pairs must be an Nx2 array with at least 100 paired holdout residuals")
        if not np.isfinite(residuals).all():
            raise ValueError("residual_pairs must contain only finite values")
        sampled_residuals = residuals[rng.integers(0, len(residuals), size=n_simulations)]
        scores = np.asarray([expected_home_score, expected_away_score]) + sampled_residuals
        simulation_method = "paired_empirical_holdout_residuals"
    else:
        scores = rng.multivariate_normal(
            [expected_home_score, expected_away_score], cov, size=n_simulations
        )
        simulation_method = "bivariate_normal_fallback"
    scores = np.maximum(np.rint(scores), 0)
    home, away = scores[:, 0], scores[:, 1]
    margin = home - away
    totals = home + away
    home_win_probability = float(np.mean(margin > 0) + 0.5 * np.mean(margin == 0))
    away_win_probability = float(np.mean(margin < 0) + 0.5 * np.mean(margin == 0))

    home_win, spread_push, home_loss = _stake_fractions(margin, -home_spread, over=True)
    away_win, away_push, away_loss = _stake_fractions(-margin, home_spread, over=True)
    over_win, total_push, over_loss = _stake_fractions(totals, total_line, over=True)
    under_win, under_push, under_loss = _stake_fractions(totals, total_line, over=False)

    return {
        "simulation_count": int(n_simulations),
        "simulation_method": simulation_method,
        "random_seed": int(seed),
        "expected_home_score": float(home.mean()),
        "expected_away_score": float(away.mean()),
        "expected_total": float(totals.mean()),
        "expected_margin": float(margin.mean()),
        "home_win_probability": home_win_probability,
        "away_win_probability": away_win_probability,
        "home_cover_probability": home_win,
        "away_cover_probability": away_win,
        "spread_push_probability": spread_push,
        "home_loss_probability": home_loss,
        "away_loss_probability": away_loss,
        "away_spread_push_probability": away_push,
        "over_probability": over_win,
        "under_probability": under_win,
        "total_push_probability": total_push,
        "over_loss_probability": over_loss,
        "under_loss_probability": under_loss,
        "under_push_probability": under_push,
        "spread_line_parts": list(spread_parts),
        "total_line_parts": list(total_parts),
    }
