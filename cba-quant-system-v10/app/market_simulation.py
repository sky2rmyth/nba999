"""CBA-specific Monte Carlo engine with split-stake Asian line settlement."""
from __future__ import annotations
import hashlib
import numpy as np
from .score_model import ScoreParameters


def stable_seed(event_id: str, model_version: str, explicit_seed: int | None = None) -> int:
    if explicit_seed is not None:
        return int(explicit_seed)
    raw = f"CBA|{event_id}|{model_version}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**32)


def split_quarter_line(line: float) -> tuple[float, ...]:
    """Split .25/.75 Asian lines into two adjacent half-unit stakes."""
    doubled = round(line * 2)
    if abs(line * 2 - doubled) < 1e-9:
        return (float(line),)
    quarter = round(line * 4)
    if abs(line * 4 - quarter) > 1e-8 or quarter % 2 == 0:
        raise ValueError("line must be an integer, half, or quarter line")
    lower = np.floor(line * 2) / 2
    upper = lower + 0.5
    return (float(lower), float(upper))


def _settlement_fractions(values: np.ndarray, line: float, *, over: bool) -> tuple[float, float, float]:
    """Return stake-weighted win, push, loss fractions for one side."""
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
    # Validate line increments before spending compute on simulation.
    spread_parts, total_parts = split_quarter_line(home_spread), split_quarter_line(total_line)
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
    margin = home - away
    total = home + away
    home_win_probability = float(np.mean(margin > 0) + 0.5 * np.mean(margin == 0))
    away_win_probability = float(np.mean(margin < 0) + 0.5 * np.mean(margin == 0))

    # Compare the raw margin with the signed handicap; quarter lines split 50/50.
    home_win, spread_push, home_loss = _settlement_fractions(margin, -home_spread, over=True)
    away_win, away_push, away_loss = _settlement_fractions(-margin, home_spread, over=True)
    over_win, total_push, over_loss = _settlement_fractions(total, total_line, over=True)
    under_win, under_push, under_loss = _settlement_fractions(total, total_line, over=False)
    # Quarter-line splits can produce a half-push plus a half-win/loss.
    return {
        "simulation_count": int(n_simulations), "random_seed": int(actual_seed),
        "expected_home_score": float(home.mean()),
        "expected_away_score": float(away.mean()),
        "expected_total": float(total.mean()),
        "expected_margin": float((home-away).mean()),
        "home_win_probability": home_win_probability,
        "away_win_probability": away_win_probability,
        "home_cover_probability": home_win, "away_cover_probability": away_win,
        "spread_push_probability": spread_push,
        "home_loss_probability": home_loss, "away_loss_probability": away_loss,
        "away_spread_push_probability": away_push,
        "over_probability": over_win, "under_probability": under_win,
        "total_push_probability": total_push,
        "over_loss_probability": over_loss, "under_loss_probability": under_loss,
        "under_push_probability": under_push,
        "spread_line_parts": list(spread_parts), "total_line_parts": list(total_parts),
    }
