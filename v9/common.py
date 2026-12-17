"""Shared math utilities. No league-specific parameters live here."""
from __future__ import annotations
import math
import random
from typing import Iterable

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))

def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def poisson_pmf(k: int, lam: float) -> float:
    if k < 0 or lam < 0:
        return 0.0
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1)) if lam else float(k == 0)

def poisson_distribution(lam: float, max_goals: int = 12) -> list[float]:
    p = [poisson_pmf(k, lam) for k in range(max_goals + 1)]
    total = sum(p)
    return [x / total for x in p]

def percentile(values: Iterable[float], q: float) -> float:
    xs = sorted(values)
    if not xs:
        raise ValueError("empty sample")
    pos = clamp(q, 0, 1) * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

def rng(seed: int | None = None) -> random.Random:
    return random.Random(seed)
