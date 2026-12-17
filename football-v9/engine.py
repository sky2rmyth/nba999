"""Football V9 isolated independent Poisson scoreline simulation core."""
from __future__ import annotations
import math, random
from dataclasses import dataclass

@dataclass(frozen=True)
class FootballInput:
    home_xg: float
    away_xg: float
    total_line: float = 2.5
    asian_home_line: float = 0.0  # handicap applied to home score; home -0.5 => -0.5
    runs: int = 200_000
    seed: int = 909

def _poisson(lam: float, rng: random.Random) -> int:
    # Knuth sampler; appropriate for typical football goal intensities.
    limit = math.exp(-lam); k = 0; p = 1.0
    while p > limit:
        k += 1; p *= rng.random()
    return k-1

def simulate(data: FootballInput) -> dict:
    if data.home_xg <= 0 or data.away_xg <= 0:
        raise ValueError("Expected goals must be positive")
    if data.runs < 10_000:
        raise ValueError("V9 requires at least 10,000 simulations")
    if not -5 <= data.asian_home_line <= 5:
        raise ValueError("asian_home_line must be between -5 and 5")
    rng = random.Random(data.seed)
    home = draw = away = over = btts = ah_win = ah_push = 0
    scorelines: dict[str,int] = {}
    for _ in range(data.runs):
        h, a = _poisson(data.home_xg,rng), _poisson(data.away_xg,rng)
        home += h>a; draw += h==a; away += h<a
        over += h+a > data.total_line
        btts += h>0 and a>0
        adjusted = h + data.asian_home_line - a
        ah_win += adjusted > 1e-9
        ah_push += abs(adjusted) <= 1e-9
        key=f"{h}-{a}"; scorelines[key]=scorelines.get(key,0)+1
    n=data.runs
    top=sorted(scorelines.items(), key=lambda kv:kv[1], reverse=True)[:10]
    ah_loss = n-ah_win-ah_push
    return {
        "model":"FOOTBALL-V9","runs":n,
        "p_home":home/n,"p_draw":draw/n,"p_away":away/n,
        "p_over":over/n,"p_under":1-over/n,
        "p_btts_yes":btts/n,"p_btts_no":1-btts/n,
        "asian_home_line":data.asian_home_line,
        "p_asian_home_win":ah_win/n,"p_asian_home_push":ah_push/n,"p_asian_home_loss":ah_loss/n,
        "top_scorelines":[{"score":k,"probability":v/n} for k,v in top],
        "status":"SIMULATED_NOT_CALIBRATED"
    }
