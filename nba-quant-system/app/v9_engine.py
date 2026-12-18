"""NBA V9 market simulation core. Inputs must be pre-game, timestamped and validated."""
from __future__ import annotations
import random
from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class NBAInput:
    expected_home_points: float
    expected_away_points: float
    total_line: float
    home_spread: float  # NORMALIZED home handicap; +5.5 means home receives 5.5, -5.5 means home gives 5.5. Convert Titan007 raw NBA line by negating it.
    runs: int = 100_000
    seed: int = 9

def simulate(data: NBAInput) -> dict:
    if data.expected_home_points <= 0 or data.expected_away_points <= 0:
        raise ValueError("Expected points must be positive")
    if data.runs < 10_000:
        raise ValueError("V9 requires at least 10,000 simulations")
    rng = random.Random(data.seed)
    # Approximate score variance; production calibration must replace these
    # defaults with league/season/team residual distributions after walk-forward fit.
    home_sd, away_sd = 11.5, 11.5
    over = home_cover = home_win = 0
    totals, margins = [], []
    for _ in range(data.runs):
        h = max(0, round(rng.gauss(data.expected_home_points, home_sd)))
        a = max(0, round(rng.gauss(data.expected_away_points, away_sd)))
        total, margin = h + a, h - a
        totals.append(total); margins.append(margin)
        over += total > data.total_line
        # Positive normalized home handicap means the home team receives points.
        home_cover += margin + data.home_spread > 0
        home_win += margin > 0
    p_over = over / data.runs
    p_cover = home_cover / data.runs
    p_win = home_win / data.runs
    return {
        "model": "NBA-V9", "runs": data.runs,
        "expected_total": data.expected_home_points + data.expected_away_points,
        "expected_margin_home": data.expected_home_points - data.expected_away_points,
        "p_over": p_over, "p_under": 1-p_over,
        "p_home_cover": p_cover, "p_away_cover": 1-p_cover,
        "p_home_win": p_win, "p_away_win": 1-p_win,
        "total_line": data.total_line, "home_spread": data.home_spread,
        "simulation_seed": data.seed, "status": "SIMULATED_NOT_CALIBRATED",
    }
