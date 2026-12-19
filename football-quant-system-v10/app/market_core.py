"""Football-only frozen-line settlement and two-way probability helpers."""
from __future__ import annotations
import math, random
from dataclasses import dataclass

class MarketError(ValueError): pass

def home_asian_handicap_from_favorite(home_team: str, away_team: str, favorite_team: str, points: float) -> float:
    """Add to home goals; negative means home is giving goals."""
    if points < 0: raise MarketError("points must be a non-negative magnitude")
    if favorite_team == home_team: return -float(points)
    if favorite_team == away_team: return float(points)
    raise MarketError("favorite team must match listed home/away team")

def _combine(parts):
    if all(x==parts[0] for x in parts): return parts[0]
    if "win" in parts and "loss" not in parts: return "half_win"
    if "loss" in parts and "win" not in parts: return "half_loss"
    return "push"

def _split_quarter(line):
    doubled=round(line*2)
    if abs(line*2-doubled)<1e-9: return [float(line)]
    if abs(line*4-round(line*4))<1e-9: return [line-.25,line+.25]
    raise MarketError("Asian lines must use quarter-goal increments")

def settle_asian_handicap(home_score:int,away_score:int,home_handicap:float)->str:
    if min(home_score,away_score)<0: raise MarketError("scores cannot be negative")
    diff=home_score-away_score
    return _combine(["win" if diff+x>0 else "loss" if diff+x<0 else "push"
                     for x in _split_quarter(home_handicap)])

def settle_total(home_score:int,away_score:int,line:float,selection:str)->str:
    if min(home_score,away_score)<0: raise MarketError("scores cannot be negative")
    selection=selection.upper()
    if selection not in {"OVER","UNDER"}: raise MarketError("selection must be OVER or UNDER")
    total=home_score+away_score; out=[]
    for part in _split_quarter(line):
        if total==part: out.append("push")
        else: out.append("win" if ((total>part)==(selection=="OVER")) else "loss")
    return _combine(out)

def settle_1x2(home_score:int,away_score:int,selection:str)->str:
    actual="HOME" if home_score>away_score else "AWAY" if away_score>home_score else "DRAW"
    if selection.upper() not in {"HOME","DRAW","AWAY"}: raise MarketError("selection must be HOME, DRAW or AWAY")
    return "win" if selection.upper()==actual else "loss"

def poisson_pmf(k:int,lam:float)->float:
    if k<0 or lam<=0: raise MarketError("invalid Poisson input")
    return math.exp(-lam+k*math.log(lam)-math.lgamma(k+1))

def score_grid(home_lambda:float,away_lambda:float,max_goals:int=12)->dict:
    if min(home_lambda,away_lambda)<=0 or not 6<=max_goals<=20: raise MarketError("invalid goal model parameters")
    hp=[poisson_pmf(i,home_lambda) for i in range(max_goals+1)]
    ap=[poisson_pmf(i,away_lambda) for i in range(max_goals+1)]
    norm=sum(hp)*sum(ap)
    out={"home":0.0,"draw":0.0,"away":0.0,"over_2_5":0.0,"under_2_5":0.0,"btts_yes":0.0,"btts_no":0.0}
    for h,p in enumerate(hp):
        for a,q in enumerate(ap):
            w=p*q/norm
            out["home" if h>a else "away" if a>h else "draw"]+=w
            out["over_2_5" if h+a>=3 else "under_2_5"]+=w
            out["btts_yes" if h>0 and a>0 else "btts_no"]+=w
    return out

def no_vig_pair_probability(odds_a:float,odds_b:float)->tuple[float,float]:
    if min(odds_a,odds_b)<=1: raise MarketError("decimal odds must exceed 1")
    a,b=1/odds_a,1/odds_b
    return a/(a+b),b/(a+b)

def evaluate_side(probability:float,decimal_odds:float,min_edge:float=.03,min_ev:float=.01)->dict:
    if not 0<=probability<=1 or decimal_odds<=1: raise MarketError("invalid probability/odds")
    implied=1/decimal_odds; ev=probability*decimal_odds-1; edge=probability-implied
    return {"probability":probability,"implied_probability":implied,"edge":edge,"expected_value":ev,
            "decision":"BET" if edge>=min_edge and ev>=min_ev else "PASS"}
