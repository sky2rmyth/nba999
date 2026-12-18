"""CBA V9 isolated simulation core; no NBA model or parameter imports."""
from __future__ import annotations
import random
from dataclasses import dataclass

@dataclass(frozen=True)
class CBAInput:
    expected_home_points: float
    expected_away_points: float
    total_line: float
    home_spread: float  # NORMALIZED home handicap; +5.5 means home receives 5.5, -5.5 means home gives 5.5. Convert Titan007 raw CBA line by negating it.
    runs: int = 100_000
    seed: int = 109

def simulate(data: CBAInput) -> dict:
    if min(data.expected_home_points, data.expected_away_points) <= 0:
        raise ValueError("Expected points must be positive")
    if data.runs < 10_000:
        raise ValueError("V9 requires at least 10,000 simulations")
    rng = random.Random(data.seed)
    # Deliberately CBA-specific calibration slots. Do not borrow NBA variance.
    home_sd, away_sd = 12.0, 12.0
    over = cover = win = 0
    for _ in range(data.runs):
        h = max(0, round(rng.gauss(data.expected_home_points, home_sd)))
        a = max(0, round(rng.gauss(data.expected_away_points, away_sd)))
        total, margin = h+a, h-a
        over += total > data.total_line
        # A normalized positive handicap is points received by the home team.
        cover += margin + data.home_spread > 0
        win += margin > 0
    p = over/data.runs; c = cover/data.runs; w = win/data.runs
    return {"model":"CBA-V9","runs":data.runs,"p_over":p,"p_under":1-p,
            "p_home_cover":c,"p_away_cover":1-c,"p_home_win":w,"p_away_win":1-w,
            "total_line":data.total_line,"home_spread":data.home_spread,
            "simulation_seed":data.seed,"status":"SIMULATED_NOT_CALIBRATED"}
