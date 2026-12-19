#!/usr/bin/env python3
"""Descriptive closing-market baseline audit; not an independent model backtest."""
from __future__ import annotations
import argparse, csv, json, math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"historical_odds"

def read_csv(path):
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def settle_margin(margin, price):
    # margin is score-after-handicap minus opponent, or total minus line for over.
    quarter=round(margin*4)/4
    frac=round(abs(quarter)*100)%100
    if frac in (25,75):
        # Quarter line is split equally across its two adjacent half-point lines.
        lower=math.floor(quarter*2)/2
        upper=lower+0.5
        m1=margin+(quarter-lower)
        m2=margin+(quarter-upper)
        def one(m):
            return price-1 if m>1e-9 else (-1.0 if m< -1e-9 else 0.0)
        return (one(m1)+one(m2))/2
    return price-1 if margin>1e-9 else (-1.0 if margin< -1e-9 else 0.0)

def add(acc, profit):
    acc["bets"]+=1
    acc["profit_units"]+=profit
    if profit>1e-9: acc["wins"]+=1
    elif profit< -1e-9: acc["losses"]+=1
    else: acc["pushes"]+=1

def summarize(acc):
    decisive=acc["wins"]+acc["losses"]
    return {
      "bets":acc["bets"],"wins":acc["wins"],"losses":acc["losses"],"pushes":acc["pushes"],
      "decisive_hit_rate":acc["wins"]/decisive if decisive else None,
      "flat_stake_roi":acc["profit_units"]/acc["bets"] if acc["bets"] else None,
      "profit_units_per_1_unit_stake":acc["profit_units"],
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sport",choices=("nba","football"),required=True)
    a=ap.parse_args()
    odds=read_csv(DATA/f"{a.sport}-closing-odds.csv")
    if not odds: raise RuntimeError("No closing odds rows available")
    pooled=defaultdict(lambda:{"bets":0,"wins":0,"losses":0,"pushes":0,"profit_units":0.0})
    books=defaultdict(lambda:defaultdict(lambda:{"bets":0,"wins":0,"losses":0,"pushes":0,"profit_units":0.0}))
    events=set()
    for r in odds:
        market=r["market"]; book=r["bookmaker"]; events.add(r["event_id"])
        hs=float(r["home_score"]); aws=float(r["away_score"])
        if market=="ML":
            prices={"home":float(r["price_home"]),"away":float(r["price_away"])}
            if r.get("price_draw") not in ("",None):
                prices["draw"]=float(r["price_draw"])
            pick=min(prices,key=prices.get)
            won=(r["result"]==pick)
            profit=prices[pick]-1 if won else -1.0
        elif market=="Spread":
            ph=float(r["price_home"]); pa=float(r["price_away"])
            pick="home" if ph<=pa else "away"
            price=ph if pick=="home" else pa
            line=float(r["line"])
            margin=(hs+line-aws) if pick=="home" else (aws-hs-line)
            profit=settle_margin(margin,price)
        elif market=="Totals":
            po=float(r["price_over"]); pu=float(r["price_under"])
            pick="over" if po<=pu else "under"
            price=po if pick=="over" else pu
            total=hs+aws; line=float(r["line"])
            margin=(total-line) if pick=="over" else (line-total)
            profit=settle_margin(margin,price)
        else:
            continue
        add(pooled[market],profit); add(books[market][book],profit)
    report={
      "created_at_utc":datetime.now(timezone.utc).isoformat(),
      "sport":a.sport,"source":"Odds-API.io Historical Closing Odds Sample v1.1.0",
      "events_with_any_odds":len(events),"rows":len(odds),
      "method":"For each bookmaker and market, choose the shortest decimal price on that market, then settle against final score and published line. Asian quarter lines split stake equally. Flat stake 1 unit. Descriptive market favourite baseline only; not an independent model prediction.",
      "settlement":"NBA uses final scores including overtime. Football uses published full-time result and 90-minute score. Pushes excluded from decisive hit rate but included in ROI.",
      "overall_by_market":{m:summarize(v) for m,v in pooled.items()},
      "by_bookmaker":{m:{b:summarize(v) for b,v in sorted(bb.items())} for m,bb in books.items()},
      "limitations":["Bookmaker rows for one game are correlated and are not independent match samples.",
                     "Closing prices only; no opening odds, CLV, injuries or pregame feature set.",
                     "Negative ROI on favourite selection is not a model failure test; it is a market baseline.",
                     "Partial 2025-26 sample only."]
    }
    (DATA/f"{a.sport}-market-baseline-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
