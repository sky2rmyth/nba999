#!/usr/bin/env python3
"""Chronological Platt calibration of NBA score-model market probabilities.

Uses Bet365 only to avoid treating many bookmakers on one event as independent.
First half of the odds sample fits market-specific calibrators; second half is
held out for evaluation. This is research-only, not production calibration.
"""
from __future__ import annotations
import argparse,csv,json,math
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"historical_odds"

def parts(line):
    q=round(line*4)
    if abs(line*4-q)>1e-8: raise ValueError(f"Unsupported line {line}")
    if q%2==0:return [line]
    lo=math.floor(line*2)/2
    return [lo,lo+0.5]

def base_result(row,market):
    hs=float(row["actual_home_score"]); aw=float(row["actual_away_score"])
    if market=="ML":
        return 1 if hs>aw else 0
    line=float(row["line"])
    margins=[]
    for part in parts(line):
        if market=="Spread": margins.append(hs+part-aw)
        else: margins.append(hs+aw-part)
    outcomes=[1 if m>1e-9 else (-1 if m< -1e-9 else 0) for m in margins]
    net=sum(outcomes)/len(outcomes)
    return 1 if net>1e-9 else (0 if net< -1e-9 else None)

def raw_base_probability(row,market):
    side=row["model_side"]
    pw=float(row["model_p_win"]); pp=float(row["model_p_push"]); pl=float(row["model_p_loss"])
    base_side={"ML":"home","Spread":"home","Totals":"over"}[market]
    pbase=pw if side==base_side else pl
    pother=pl if side==base_side else pw
    denom=pbase+pother
    return pbase/denom if denom>0 else 0.5,pp

def logit(p):
    p=min(max(float(p),1e-5),1-1e-5)
    return math.log(p/(1-p))

def sigmoid(x):
    if x>=0:
        z=math.exp(-x); return 1/(1+z)
    z=math.exp(x); return z/(1+z)

def moneyline_profit(home_score,away_score,side,price):
    home_score=float(home_score); away_score=float(away_score)
    if side=="home" and home_score>away_score: return float(price)-1
    if side=="away" and away_score>home_score: return float(price)-1
    return -1.0

def line_profit(hs,aw,line,market,side,price):
    outcomes=[]
    for part in parts(line):
        if market=="Spread":
            margin=hs+part-aw if side=="home" else aw-hs-part
        else:
            margin=hs+aw-part if side=="over" else part-hs-aw
        outcomes.append(price-1 if margin>0 else (-1.0 if margin<0 else 0.0))
    return sum(outcomes)/len(outcomes)

def add(acc,p):
    acc["bets"]+=1; acc["profit"]+=p
    acc.setdefault("profit_samples",[]).append(float(p))
    if p>1e-9:acc["wins"]+=1
    elif p< -1e-9:acc["losses"]+=1
    else:acc["pushes"]+=1

def finish(a):
    n=a["wins"]+a["losses"]
    profits=np.asarray(a.get("profit_samples",[]),dtype=float)
    roi_ci=None
    if len(profits)>=30:
        rng=np.random.default_rng(20261219)
        samples=rng.integers(0,len(profits),size=(2000,len(profits)))
        means=profits[samples].mean(axis=1)
        roi_ci=[float(np.quantile(means,0.025)),float(np.quantile(means,0.975))]
    return {"bets":a["bets"],"wins":a["wins"],"losses":a["losses"],"pushes":a["pushes"],
      "decisive_hit_rate":a["wins"]/n if n else None,
      "flat_stake_roi":a["profit"]/a["bets"] if a["bets"] else None,
      "flat_stake_roi_95_ci":roi_ci,"profit_units":a["profit"]}


def probability_quality(probabilities, labels, bins=10):
    """Out-of-sample probability quality: Brier, log loss, ECE and reliability bins."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=float)
    if p.ndim != 1 or y.ndim != 1 or len(p) != len(y) or len(p) == 0:
        raise ValueError("probabilities and labels must be non-empty aligned vectors")
    if not np.isfinite(p).all() or not np.isfinite(y).all() or np.any((p < 0) | (p > 1)) or np.any((y < 0) | (y > 1)):
        raise ValueError("probabilities and labels must be finite values in [0,1]")
    clipped = np.clip(p, 1e-8, 1-1e-8)
    brier = float(np.mean((p-y)**2))
    logloss = float(-np.mean(y*np.log(clipped) + (1-y)*np.log(1-clipped)))
    edges = np.linspace(0.0, 1.0, bins+1)
    reliability = []
    ece = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i+1] if i < bins-1 else p <= edges[i+1])
        if not np.any(mask):
            continue
        confidence = float(np.mean(p[mask]))
        observed = float(np.mean(y[mask]))
        count = int(np.sum(mask))
        ece += count/len(p) * abs(confidence-observed)
        reliability.append({"bin_lower":float(edges[i]),"bin_upper":float(edges[i+1]),
                            "count":count,"mean_probability":confidence,"observed_frequency":observed})
    return {"brier":brier,"log_loss":logloss,"ece_10_bins":float(ece),
            "sample_count":int(len(p)),"reliability_bins":reliability}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--sport",choices=("nba",),required=True); args=ap.parse_args()
    path=DATA/"nba-model-odds-backtest.csv"
    with path.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    rows=[r for r in rows if r["bookmaker"]=="Bet365"]
    dates=sorted({r["kickoff_utc"][:10] for r in rows})
    if len(dates)<30: raise RuntimeError("Not enough unique dates for chronological calibration")
    cut=dates[len(dates)//2]
    report={"created_at_utc":datetime.now(timezone.utc).isoformat(),
      "method":"Per-market Platt scaling on the first half of unique dates; second half is held out. Bet365 only (one row per event/market).",
      "calibration_cutoff_date_inclusive":cut,"calibration_date_range":[dates[0],dates[len(dates)//2-1]],
      "test_date_range":[cut,dates[-1]],"markets":{}}
    out=[]
    for market in ("ML","Spread","Totals"):
        mr=[r for r in rows if r["market"]==market]
        train=[r for r in mr if r["kickoff_utc"][:10]<cut and base_result(r,market) is not None]
        test=[r for r in mr if r["kickoff_utc"][:10]>=cut]
        if len(train)<100 or len(test)<100: raise RuntimeError(f"Insufficient calibration/test rows for {market}: {len(train)}/{len(test)}")
        x_train=np.asarray([[logit(raw_base_probability(r,market)[0])] for r in train],float)
        y_train=np.asarray([base_result(r,market) for r in train],int)
        if len(set(y_train.tolist()))<2: raise RuntimeError(f"Calibration labels have only one class for {market}")
        cal=LogisticRegression(C=1.0,solver="lbfgs",max_iter=2000)
        cal.fit(x_train,y_train)
        raw_acc={"bets":0,"wins":0,"losses":0,"pushes":0,"profit":0.0}
        fav_acc={"bets":0,"wins":0,"losses":0,"pushes":0,"profit":0.0}
        cal_acc={"bets":0,"wins":0,"losses":0,"pushes":0,"profit":0.0}
        raw_probs=[]; cal_probs=[]; market_probs=[]; labels=[]
        for r in test:
            pbase,pp=raw_base_probability(r,market)
            pcal=sigmoid(float(cal.predict_proba([[logit(pbase)]])[0][1]))
            pcal_full=pcal*(1-pp)
            pother_full=(1-pcal)*(1-pp)
            if market=="ML":
                oh=float(r["model_selected_price"]) if r["model_side"]=="home" else None
                # Read both original prices from the odds sample row is not in the backtest export;
                # the selected side and price are enough to reconstruct the raw pick only.
                # For calibrated selection, use the selected price if its side is retained,
                # and its opposite-side price is loaded from the archived closing-odds table below.
                base_side="home"
            elif market=="Spread": base_side="home"
            else: base_side="over"
            # Locate the exact bookmaker/event/market row for both side prices.
            # The source closing-odds file is part of the same archived sample.
            if market=="ML":
                # prices are injected from the original odds archive in the lookup below
                pass
            # Outcome for the base side, with quarter-line pushes excluded from hit-rate.
            y=base_result(r,market)
            source=price_lookup[(r["event_id"],market)]
            if market in ("ML","Spread"):
                inv_home=1.0/float(source["price_home"])
                inv_away=1.0/float(source["price_away"])
                market_base_probability=inv_home/(inv_home+inv_away)
            else:
                inv_over=1.0/float(source["price_over"])
                inv_under=1.0/float(source["price_under"])
                market_base_probability=inv_over/(inv_over+inv_under)
            labels.append(y); raw_probs.append(pbase); cal_probs.append(pcal)
            market_probs.append(market_base_probability)
            # Raw model and market favourite profits are already independently settled.
            add(raw_acc,float(r["actual_profit_units"]))
            add(fav_acc,float(r["market_favourite_profit_units"]))
            # Use the exact side price from the odds source and compare both EVs.
            if market=="ML":
                ph=float(source["price_home"]); pa=float(source["price_away"])
                evh=pcal*ph-1; eva=(1-pcal)*pa-1
                pick="home" if evh>=eva else "away"
                price=ph if pick=="home" else pa
                profit=moneyline_profit(r["actual_home_score"],r["actual_away_score"],pick,price)
            elif market=="Spread":
                line=float(r["line"]); ph=float(source["price_home"]); pa=float(source["price_away"])
                home_probs=(pcal_full,pp,pother_full); away_probs=(pother_full,pp,pcal_full)
                evh=home_probs[0]*(ph-1)-home_probs[2]
                eva=away_probs[0]*(pa-1)-away_probs[2]
                pick="home" if evh>=eva else "away"; price=ph if pick=="home" else pa
                profit=line_profit(float(r["actual_home_score"]),float(r["actual_away_score"]),line,market,pick,price)
            else:
                line=float(r["line"]); po=float(source["price_over"]); pu=float(source["price_under"])
                over_probs=(pcal_full,pp,pother_full); under_probs=(pother_full,pp,pcal_full)
                evo=over_probs[0]*(po-1)-over_probs[2]
                evu=under_probs[0]*(pu-1)-under_probs[2]
                pick="over" if evo>=evu else "under"; price=po if pick=="over" else pu
                profit=line_profit(float(r["actual_home_score"]),float(r["actual_away_score"]),line,market,pick,price)
            add(cal_acc,profit)
            out.append({"event_id":r["event_id"],"kickoff_utc":r["kickoff_utc"],"market":market,
              "bookmaker":"Bet365","raw_base_probability":pbase,"calibrated_base_probability":pcal,
              "base_side":base_side,"calibrated_pick":pick,"calibrated_pick_price":price,
              "calibrated_expected_value":max(evh,eva) if market!="Totals" else max(evo,evu),
              "actual_profit_units":profit,"raw_model_profit_units":float(r["actual_profit_units"]),
              "market_favourite_profit_units":float(r["market_favourite_profit_units"])})
        valid=[i for i,y in enumerate(labels) if y is not None]
        labels_arr=np.asarray([labels[i] for i in valid],float)
        raw_arr=np.asarray([raw_probs[i] for i in valid],float)
        cal_arr=np.asarray([cal_probs[i] for i in valid],float)
        market_arr=np.asarray([market_probs[i] for i in valid],float)
        report["markets"][market]={
          "calibration_rows":len(train),"test_rows":len(test),
          "calibrator":{"type":"Platt logistic","slope":float(cal.coef_[0][0]),"intercept":float(cal.intercept_[0])},
          "test_conditional_brier_raw":float(np.mean((raw_arr-labels_arr)**2)),
          "test_conditional_brier_calibrated":float(np.mean((cal_arr-labels_arr)**2)),
          "raw_probability_quality":probability_quality(raw_arr,labels_arr),
          "calibrated_probability_quality":probability_quality(cal_arr,labels_arr),
          "no_vig_market_probability_quality":probability_quality(market_arr,labels_arr),
          "raw_model_test":finish(raw_acc),"market_favourite_test":finish(fav_acc),
          "calibrated_model_test":finish(cal_acc)}
    (DATA/"nba-calibrated-market-backtest.csv").write_text("",encoding="utf-8")
    with (DATA/"nba-calibrated-market-backtest.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    (DATA/"nba-calibrated-market-backtest-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

# Loaded lazily after defining functions; keeps all calibration inputs on the exact source event key.
price_lookup={}
if __name__=="__main__":
    odds_path=DATA/"nba-closing-odds.csv"
    with odds_path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["bookmaker"]=="Bet365":
                price_lookup[(row["event_id"],row["market"])]=row
    main()
