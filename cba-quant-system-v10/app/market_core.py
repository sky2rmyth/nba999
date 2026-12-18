"""Market mathematics shared only within this sport package; no cross-sport imports."""
from __future__ import annotations
import math
import random
from dataclasses import dataclass

class MarketError(ValueError): pass

def home_spread_from_favorite(home_team: str, away_team: str, favorite_team: str, points: float) -> float:
    """Return additive home handicap: negative means home gives points."""
    if points < 0: raise MarketError("points must be a non-negative magnitude")
    if favorite_team == home_team: return -float(points)
    if favorite_team == away_team: return float(points)
    raise MarketError("favorite team must match home or away team exactly")

def settle_spread(home_score: float, away_score: float, home_handicap: float) -> str:
    """Settle a frozen home handicap; supports quarter lines and half wins/losses."""
    margin = float(home_score) + float(home_handicap) - float(away_score)
    parts = [margin] if abs(home_handicap * 2 - round(home_handicap * 2)) < 1e-9 else [margin - .25, margin + .25]
    results = ["win" if x > 0 else "loss" if x < 0 else "push" for x in parts]
    return _combine(results)

def settle_total(home_score: float, away_score: float, line: float, selection: str) -> str:
    selection = selection.upper()
    if selection not in {"OVER", "UNDER"}: raise MarketError("selection must be OVER or UNDER")
    total = float(home_score) + float(away_score)
    parts = [float(line)] if abs(line * 2 - round(line * 2)) < 1e-9 else [line - .25, line + .25]
    results=[]
    for part in parts:
        if total == part: results.append("push")
        else: results.append("win" if ((total > part) == (selection == "OVER")) else "loss")
    return _combine(results)

def _combine(results):
    if all(x == results[0] for x in results): return results[0]
    if "win" in results and "loss" not in results: return "half_win"
    if "loss" in results and "win" not in results: return "half_loss"
    return "push"

def no_vig_pair_probability(odds_a: float, odds_b: float) -> tuple[float,float]:
    if odds_a <= 1 or odds_b <= 1: raise MarketError("decimal odds must exceed 1")
    a,b=1/odds_a,1/odds_b
    return a/(a+b), b/(a+b)

@dataclass(frozen=True)
class Simulation:
    runs: int
    seed: int
    home_cover: float
    away_cover: float
    over: float
    under: float
    mean_home: float
    mean_away: float
    mean_total: float
    mean_margin: float

def simulate(home_mean: float, away_mean: float, home_sd: float, away_sd: float,
             correlation: float, home_handicap: float, total_line: float,
             runs: int = 50000, seed: int = 20261218) -> Simulation:
    if runs < 1000: raise MarketError("at least 1000 simulation runs required")
    if home_sd <= 0 or away_sd <= 0 or not -0.95 <= correlation <= .95:
        raise MarketError("invalid score uncertainty/correlation")
    rng=random.Random(seed); hcov=acov=over=0; sh=sa=st=sm=0
    orth=math.sqrt(1-correlation*correlation)
    for _ in range(runs):
        z1=rng.gauss(0,1); z2=rng.gauss(0,1)
        h=max(0,home_mean+home_sd*z1)
        a=max(0,away_mean+away_sd*(correlation*z1+orth*z2))
        hcov += (h+home_handicap>a); acov += (h+home_handicap<a)
        over += (h+a>total_line)
        sh+=h; sa+=a; st+=h+a; sm+=h-a
    return Simulation(runs,seed,hcov/runs,acov/runs,over/runs,1-over/runs,
                      sh/runs,sa/runs,st/runs,sm/runs)

def evaluate_side(probability: float, decimal_odds: float, min_edge: float=.03,
                  min_ev: float=.01) -> dict:
    if not 0 <= probability <= 1 or decimal_odds <= 1: raise MarketError("invalid probability/odds")
    market_p=1/decimal_odds
    ev=probability*decimal_odds-1
    edge=probability-market_p
    return {"probability":probability,"implied_probability":market_p,"edge":edge,
            "expected_value":ev,"decision":"BET" if edge>=min_edge and ev>=min_ev else "PASS"}
