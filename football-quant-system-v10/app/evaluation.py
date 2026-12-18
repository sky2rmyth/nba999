"""Football frozen-line settlement and chronological evaluation helpers."""
from __future__ import annotations
from datetime import datetime
import math
from typing import Any


def _dt(x):
    return datetime.fromisoformat(x.replace("Z","+00:00"))


def chronological_walk_forward(records: list[dict[str,Any]],train_fraction: float=.7):
    if not 0<train_fraction<1: raise ValueError("train_fraction must be between zero and one")
    ordered=sorted(records,key=lambda x:_dt(x["event_time"]))
    if len(ordered)<2: raise ValueError("at least two events required")
    cut=max(1,min(len(ordered)-1,int(len(ordered)*train_fraction)))
    return {"train":ordered[:cut],"test":ordered[cut:]}


def settle_football(market: str,selection: str,line: float|None,
                    home_score: int,away_score: int) -> str:
    if min(home_score,away_score)<0: raise ValueError("scores cannot be negative")
    if market=="1x2":
        actual="HOME" if home_score>away_score else "AWAY" if away_score>home_score else "DRAW"
        return "win" if selection==actual else "loss"
    if market=="total":
        if line is None: raise ValueError("total settlement requires frozen line")
        # Quarter-goal lines split into two equal stakes.
        parts=[line] if abs(line*2-round(line*2))<1e-9 else [line-.25,line+.25]
        returns=[]
        for part in parts:
            if home_score+away_score>part: returns.append("win" if selection=="OVER" else "loss")
            elif home_score+away_score<part: returns.append("win" if selection=="UNDER" else "loss")
            else: returns.append("push")
        if all(x=="win" for x in returns): return "win"
        if all(x=="loss" for x in returns): return "loss"
        if all(x=="push" for x in returns): return "push"
        if "win" in returns and "loss" not in returns: return "half_win"
        if "loss" in returns and "win" not in returns: return "half_loss"
        return "push"
    raise ValueError("supported settlement markets: 1x2, total")


def evaluate_records(records: list[dict[str,Any]]) -> dict[str,Any]:
    bets=[r for r in records if r.get("settlement") in {"win","loss","half_win","half_loss","push"}
          and r.get("selection")!="NO_BET" and r.get("odds") is not None]
    settled=[r for r in bets if r["settlement"]!="push"]
    wins=sum(r["settlement"] in {"win","half_win"} for r in settled)
    losses=sum(r["settlement"] in {"loss","half_loss"} for r in settled)
    units=[]
    brier=[]; logloss=[]
    for r in bets:
        status=r["settlement"]
        profit=(float(r["odds"])-1 if status=="win" else
                (float(r["odds"])-1)/2 if status=="half_win" else
                -.5 if status=="half_loss" else -1 if status=="loss" else 0)
        units.append(profit)
        p=r.get("conditional_probability")
        if p is not None and status in {"win","loss"}:
            p=min(max(float(p),1e-12),1-1e-12); y=float(status=="win")
            brier.append((p-y)**2); logloss.append(-(y*math.log(p)+(1-y)*math.log(1-p)))
    equity=peak=1.0; drawdown=0.0
    for ret in units:
        equity+=ret
        peak=max(peak,equity)
        if peak>0: drawdown=max(drawdown,(peak-equity)/peak)
    return {"bet_count":len(bets),"decisive_count":len(settled),"wins":wins,"losses":losses,
            "win_rate":wins/len(settled) if settled else None,"net_units":sum(units),
            "roi":sum(units)/len(bets) if bets else None,"max_drawdown":drawdown if bets else None,
            "brier_score":sum(brier)/len(brier) if brier else None,
            "log_loss":sum(logloss)/len(logloss) if logloss else None,
            "calibration_sample_count":len(brier)}
