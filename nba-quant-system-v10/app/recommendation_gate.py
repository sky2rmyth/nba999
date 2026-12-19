"""Selective high-precision recommendation gate.

Always returns a directional lean for each market. A lean is promoted to a
formal recommendation only when out-of-sample calibration evidence, sample
size, probability lower bound, market edge and expected value all pass.
This module deliberately does not manufacture calibration from score-only data.
"""
from __future__ import annotations
import math

def wilson_lower_bound(wins: int, n: int, z: float = 1.96) -> float:
    if n <= 0 or wins < 0 or wins > n:
        raise ValueError("invalid binomial counts")
    p = wins / n
    d = 1 + z*z/n
    centre = p + z*z/(2*n)
    radius = z * math.sqrt((p*(1-p) + z*z/(4*n))/n)
    return (centre-radius)/d

def evaluate_direction(*, probability: float, decimal_odds: float | None,
                        calibration_n: int = 0, calibration_wins: int = 0,
                        calibrated: bool = False, min_probability: float = .65,
                        min_lower_bound: float = .60, min_samples: int = 50,
                        min_edge: float = .04, min_ev: float = .02) -> dict:
    """Return a direction and evidence-based status; probability is 0..1."""
    if not 0 <= probability <= 1:
        raise ValueError("probability must be between 0 and 1")
    if decimal_odds is not None and decimal_odds <= 1:
        raise ValueError("decimal odds must exceed 1")
    lower = wilson_lower_bound(calibration_wins, calibration_n) if calibration_n else None
    implied = 1 / decimal_odds if decimal_odds else None
    edge = probability - implied if implied is not None else None
    ev = probability * decimal_odds - 1 if decimal_odds is not None else None
    checks = {
        "calibrated": bool(calibrated),
        "minimum_sample": calibration_n >= min_samples,
        "probability": probability >= min_probability,
        "confidence_bound": lower is not None and lower >= min_lower_bound,
        "market_edge": edge is not None and edge >= min_edge,
        "positive_ev": ev is not None and ev >= min_ev,
    }
    eligible = all(checks.values())
    return {
        "probability": probability, "wilson_lower_95": lower,
        "calibration_n": calibration_n, "calibration_wins": calibration_wins,
        "implied_probability": implied, "edge": edge, "expected_value": ev,
        "checks": checks,
        "status": "RECOMMEND" if eligible else "DIRECTIONAL_LEAN_ONLY",
        "reason": "All high-precision release gates passed" if eligible else
                  "Directional forecast retained; formal recommendation blocked by missing or failed evidence",
    }

def choose_binary_market(*, probability_a: float, label_a: str, label_b: str,
                         decimal_odds_a: float | None = None,
                         decimal_odds_b: float | None = None,
                         calibration_a: dict | None = None,
                         calibration_b: dict | None = None) -> dict:
    """Select the higher-probability side, never biasing toward either side."""
    if not 0 <= probability_a <= 1:
        raise ValueError("probability_a must be between 0 and 1")
    probability_b = 1 - probability_a
    ca, cb = calibration_a or {}, calibration_b or {}
    a = evaluate_direction(probability=probability_a, decimal_odds=decimal_odds_a, **ca)
    b = evaluate_direction(probability=probability_b, decimal_odds=decimal_odds_b, **cb)
    selected = "A" if probability_a >= probability_b else "B"
    chosen = a if selected == "A" else b
    return {"direction": label_a if selected == "A" else label_b,
            "selected_side": selected, "selected": chosen,
            "both_sides": {label_a: a, label_b: b}}
