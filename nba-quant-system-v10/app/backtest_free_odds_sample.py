#!/usr/bin/env python3
"""Walk-forward NBA score-model backtest against licensed historical closing odds.

Training cutoff is strictly before the first odds-sample date. During the test
window, team histories update only after all games on a UTC date are predicted.
The sample is partial 2025-26 and this script does not change the production model.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
ODDS_DIR=DATA/"historical_odds"
CACHE=DATA/"training"/"completed-games-cache.jsonl"
FEATURES=["home_pf5","home_pa5","home_pf10","home_pa10","home_win10","home_rest","home_games",
          "away_pf5","away_pa5","away_pf10","away_pa10","away_win10","away_rest","away_games",
          "form_pf_diff5","form_pa_diff5","form_win_diff10"]
N_SIM=20000
ALIASES={"LA Clippers":"LA Clippers"}

def parse_time(value):
    if isinstance(value,datetime): dt=value
    else: dt=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    if dt.tzinfo is None: dt=dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)

def read_cache():
    if not CACHE.exists(): raise FileNotFoundError(f"Missing verified completed-game cache: {CACHE}")
    games=[]
    with CACHE.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            g=json.loads(line)
            date=g.get("date") or g.get("datetime")
            if not date or g.get("home_score") is None or g.get("away_score") is None: continue
            g["_dt"]=parse_time(date)
            g["home_team"]=ALIASES.get(g["home_team"],g["home_team"])
            g["away_team"]=ALIASES.get(g["away_team"],g["away_team"])
            games.append(g)
    return sorted(games,key=lambda x:(x["_dt"],str(x.get("game_id",""))))

def form(hist,last,team,day):
    h=list(hist[team])
    if len(h)<5: return None
    a=h[-5:]; b=h[-10:]
    rest=(day-last[team]).days if team in last else 7
    return {"pf5":float(np.mean([x["pf"] for x in a])),
            "pa5":float(np.mean([x["pa"] for x in a])),
            "pf10":float(np.mean([x["pf"] for x in b])),
            "pa10":float(np.mean([x["pa"] for x in b])),
            "win10":float(np.mean([x["win"] for x in b])),
            "rest":float(min(max(rest,0),7)),"games":float(len(h))}

def vector(hf,af):
    return [hf["pf5"],hf["pa5"],hf["pf10"],hf["pa10"],hf["win10"],hf["rest"],hf["games"],
            af["pf5"],af["pa5"],af["pf10"],af["pa10"],af["win10"],af["rest"],af["games"],
            hf["pf5"]-af["pf5"],hf["pa5"]-af["pa5"],hf["win10"]-af["win10"]]

def update_history(day_games,hist,last):
    # All games on the date are applied after predictions/features for that date.
    for g in day_games:
        day=g["_dt"].date()
        h=g["home_team"]; a=g["away_team"]
        hs=float(g["home_score"]); aws=float(g["away_score"])
        hist[h].append({"pf":hs,"pa":aws,"win":float(hs>aws)})
        hist[a].append({"pf":aws,"pa":hs,"win":float(aws>hs)})
        last[h]=day; last[a]=day

def build_training(games,cutoff):
    hist=defaultdict(lambda:deque(maxlen=10)); last={}
    X=[]; yh=[]; ya=[]; dates=[]
    pre=[g for g in games if g["_dt"].date()<cutoff]
    grouped=defaultdict(list)
    for g in pre: grouped[g["_dt"].date()].append(g)
    for day in sorted(grouped):
        day_games=grouped[day]
        for g in day_games:
            hf=form(hist,last,g["home_team"],day); af=form(hist,last,g["away_team"],day)
            if hf and af:
                X.append(vector(hf,af)); yh.append(float(g["home_score"])); ya.append(float(g["away_score"])); dates.append(day)
        update_history(day_games,hist,last)
    if len(X)<1000: raise RuntimeError(f"Insufficient pre-sample training examples: {len(X)}")
    return np.asarray(X,float),np.asarray(yh,float),np.asarray(ya,float),np.asarray(dates,dtype="datetime64[D]"),hist,last

def model():
    return HistGradientBoostingRegressor(max_iter=250,learning_rate=.05,max_leaf_nodes=15,
                                         l2_regularization=2,random_state=42)

def fit_models(X,yh,ya,dates):
    unique=sorted(set(dates.tolist()))
    val_start=unique[max(1,int(len(unique)*.8))]
    train_mask=dates<val_start; val_mask=~train_mask
    if train_mask.sum()<500 or val_mask.sum()<100:
        raise RuntimeError("Not enough chronological validation data for residual simulation")
    mhv=model(); mav=model()
    mhv.fit(X[train_mask],yh[train_mask]); mav.fit(X[train_mask],ya[train_mask])
    rh=yh[val_mask]-mhv.predict(X[val_mask]); ra=ya[val_mask]-mav.predict(X[val_mask])
    residuals=np.column_stack([rh,ra])
    if len(residuals)<100: raise RuntimeError("Too few paired validation residuals")
    mh=model(); ma=model()
    mh.fit(X,yh); ma.fit(X,ya)
    return mh,ma,residuals,{"training_rows":int(len(X)),"validation_rows":int(len(residuals)),
      "validation_start_date":str(val_start),"residual_home_std":float(np.std(rh)),
      "residual_away_std":float(np.std(ra)),"residual_correlation":float(np.corrcoef(rh,ra)[0,1])}

def line_parts(line):
    q=round(float(line)*4)
    if abs(float(line)*4-q)>1e-8: raise ValueError(f"Unsupported line {line}")
    if q%2==0: return [float(line)]
    lower=math.floor(float(line)*2)/2
    return [lower,lower+0.5]

def fractions(margins):
    win=float(np.mean(margins>1e-9)); push=float(np.mean(np.abs(margins)<=1e-9))
    loss=float(np.mean(margins< -1e-9))
    return win,push,loss

def line_prob(scores_h,scores_a,line,market,side):
    parts=line_parts(line); vals=[]
    total=scores_h+scores_a
    for part in parts:
        if market=="Spread":
            margin=scores_h+part-scores_a if side=="home" else scores_a-scores_h-part
        elif market=="Totals":
            margin=total-part if side=="over" else part-total
        else: raise ValueError(market)
        vals.append(fractions(margin))
    return tuple(float(np.mean([v[i] for v in vals])) for i in range(3))

def ev(p,price):
    return p[0]*(price-1)-p[2]

def actual_profit(hs,aws,line,market,side,price):
    # Deterministic settlement with the same split-quarter logic as probability.
    parts=line_parts(line); profits=[]
    for part in parts:
        if market=="Spread":
            margin=hs+part-aws if side=="home" else aws-hs-part
        else:
            total=hs+aws
            margin=total-part if side=="over" else part-total
        profits.append(price-1 if margin>0 else (-1.0 if margin<0 else 0.0))
    return float(np.mean(profits))

def add_metric(acc,profit):
    acc["bets"]+=1; acc["profit"]+=profit
    if profit>1e-9: acc["wins"]+=1
    elif profit< -1e-9: acc["losses"]+=1
    else: acc["pushes"]+=1

def finish(acc):
    decisive=acc["wins"]+acc["losses"]
    return {"bets":acc["bets"],"wins":acc["wins"],"losses":acc["losses"],"pushes":acc["pushes"],
      "decisive_hit_rate":acc["wins"]/decisive if decisive else None,
      "flat_stake_roi":acc["profit"]/acc["bets"] if acc["bets"] else None,
      "profit_units":acc["profit"]}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sport",choices=("nba",),required=True)
    args=ap.parse_args()
    odds_path=ODDS_DIR/"nba-closing-odds.csv"; events_path=ODDS_DIR/"nba-events.csv"
    if not odds_path.exists() or not events_path.exists(): raise FileNotFoundError("Run acquire_free_odds_sample.py first")
    with odds_path.open(encoding="utf-8-sig",newline="") as f: odds=list(csv.DictReader(f))
    with events_path.open(encoding="utf-8-sig",newline="") as f: events=list(csv.DictReader(f))
    events_by_day=defaultdict(list)
    for e in events: events_by_day[parse_time(e["kickoff_utc"]).date()].append(e)
    first_day=min(events_by_day); last_day=max(events_by_day)
    games=read_cache()
    X,yh,ya,dates,hist,last=build_training(games,first_day)
    mh,ma,residuals,training=fit_models(X,yh,ya,dates)
    games_by_day=defaultdict(list)
    for g in games:
        day=g["_dt"].date()
        if first_day<=day<=last_day: games_by_day[day].append(g)
    odds_by_event=defaultdict(list)
    for r in odds: odds_by_event[r["event_id"]].append(r)
    event_prediction={}; output=[]; unmatched=[]
    market_model=defaultdict(lambda:{"bets":0,"wins":0,"losses":0,"pushes":0,"profit":0.0})
    market_fav=defaultdict(lambda:{"bets":0,"wins":0,"losses":0,"pushes":0,"profit":0.0})
    market_model_bet365=defaultdict(lambda:{"bets":0,"wins":0,"losses":0,"pushes":0,"profit":0.0})
    market_fav_bet365=defaultdict(lambda:{"bets":0,"wins":0,"losses":0,"pushes":0,"profit":0.0})
    event_count=0; no_feature=0
    for day in sorted(events_by_day):
        day_preds={}
        for e in events_by_day[day]:
            home=ALIASES.get(e["home_team"],e["home_team"]); away=ALIASES.get(e["away_team"],e["away_team"])
            hf=form(hist,last,home,day); af=form(hist,last,away,day)
            if not hf or not af:
                no_feature+=1; continue
            x=np.asarray([vector(hf,af)],dtype=float)
            ph=float(mh.predict(x)[0]); pa=float(ma.predict(x)[0])
            seed=int(hashlib.sha256(str(e["event_id"]).encode()).hexdigest()[:8],16)
            rng=np.random.default_rng(seed)
            idx=rng.integers(0,len(residuals),size=N_SIM)
            sims=np.rint(np.column_stack([ph,pa])+residuals[idx])
            sh=np.maximum(sims[:,0],0); sa=np.maximum(sims[:,1],0)
            day_preds[e["event_id"]]={"home":home,"away":away,"pred_home":ph,"pred_away":pa,"sim_home":sh,"sim_away":sa}
        # Evaluate every bookmaker row for today's events before adding today's scores.
        for event_id,pred in day_preds.items():
            event_count+=1
            for r in odds_by_event[event_id]:
                market=r["market"]; hs=float(r["home_score"]); aws=float(r["away_score"])
                if market=="ML":
                    tie=float(np.mean(pred["sim_home"]==pred["sim_away"]))
                    p_home=float(np.mean(pred["sim_home"]>pred["sim_away"]))+0.5*tie
                    p_away=1-p_home
                    oh=float(r["price_home"]); oa=float(r["price_away"])
                    evh=p_home*oh-1; eva=p_away*oa-1
                    side="home" if evh>=eva else "away"
                    p=(p_home,0.0,p_away) if side=="home" else (p_away,0.0,p_home)
                    price=oh if side=="home" else oa
                    profit=price-1 if r["result"]==side else -1.0
                    fav="home" if oh<=oa else "away"
                    fav_price=oh if fav=="home" else oa
                    favprofit=(fav_price-1 if r["result"]==fav else -1.0)
                    push=0.0
                    evbest=max(evh,eva)
                elif market=="Spread":
                    line=float(r["line"]); oh=float(r["price_home"]); oa=float(r["price_away"])
                    hp=line_prob(pred["sim_home"],pred["sim_away"],line,market,"home")
                    ap=line_prob(pred["sim_home"],pred["sim_away"],line,market,"away")
                    evh=ev(hp,oh); eva=ev(ap,oa)
                    side="home" if evh>=eva else "away"; p=hp if side=="home" else ap
                    price=oh if side=="home" else oa
                    profit=actual_profit(hs,aws,line,market,side,price)
                    fav="home" if oh<=oa else "away"
                    favprofit=actual_profit(hs,aws,line,market,fav,oh if fav=="home" else oa)
                    push=p[1]; evbest=max(evh,eva)
                else:
                    line=float(r["line"]); oo=float(r["price_over"]); ou=float(r["price_under"])
                    op=line_prob(pred["sim_home"],pred["sim_away"],line,market,"over")
                    up=line_prob(pred["sim_home"],pred["sim_away"],line,market,"under")
                    evo=ev(op,oo); evu=ev(up,ou)
                    side="over" if evo>=evu else "under"; p=op if side=="over" else up
                    price=oo if side=="over" else ou
                    profit=actual_profit(hs,aws,line,market,side,price)
                    fav="over" if oo<=ou else "under"
                    favprofit=actual_profit(hs,aws,line,market,fav,oo if fav=="over" else ou)
                    push=p[1]; evbest=max(evo,evu)
                add_metric(market_model[market],profit); add_metric(market_fav[market],favprofit)
                if r["bookmaker"]=="Bet365":
                    add_metric(market_model_bet365[market],profit); add_metric(market_fav_bet365[market],favprofit)
                output.append({"event_id":event_id,"kickoff_utc":r["kickoff_utc"],"home_team":r["home_team"],
                  "away_team":r["away_team"],"bookmaker":r["bookmaker"],"market":market,"line":r["line"],
                  "model_side":side,"model_p_win":p[0],"model_p_push":push,"model_p_loss":p[2],
                  "model_selected_price":price,"model_expected_value_per_unit":evbest,
                  "market_favourite_side":fav,"actual_profit_units":profit,
                  "market_favourite_profit_units":favprofit,"pred_home_score":pred["pred_home"],
                  "pred_away_score":pred["pred_away"],"actual_home_score":hs,"actual_away_score":aws})
        update_history(games_by_day.get(day,[]),hist,last)
    if event_count<500: raise RuntimeError(f"Only {event_count} odds events were modelled; expected at least 500")
    with (ODDS_DIR/"nba-model-odds-backtest.csv").open("w",encoding="utf-8",newline="") as f:
        fields=list(output[0].keys()); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(output)
    report={"created_at_utc":datetime.now(timezone.utc).isoformat(),"model_version":"NBA-SCORE-V1 + EMPIRICAL-PAIRED-RESIDUAL-MC",
      "sample":"Odds-API.io CC BY 4.0 closing odds sample v1.1.0; NBA only",
      "test_window":{"first_date":str(first_day),"last_date":str(last_day)},
      "training_cutoff_exclusive":str(first_day),"training_data":"Verified completed-games-cache.jsonl; only games before first odds sample date used for model fitting.",
      "chronology":"All matches on each UTC date are predicted before any result from that date updates team form. Test-period games update team history only after that date's predictions.",
      "training":training,"simulation_count_per_event":N_SIM,"odds_events_predicted":event_count,
      "events_in_odds_sample":len(events),"events_without_features":no_feature,
      "odds_rows_evaluated":len(output),
      "model_selected_by_market":{m:finish(v) for m,v in market_model.items()},
      "shortest_price_market_baseline_by_market":{m:finish(v) for m,v in market_fav.items()},
      "single_bookmaker_bet365_model_by_market":{m:finish(v) for m,v in market_model_bet365.items()},
      "single_bookmaker_bet365_favourite_baseline_by_market":{m:finish(v) for m,v in market_fav_bet365.items()},
      "interpretation":"Exploratory out-of-time score-model-to-market backtest, not production calibration. Bookmaker rows from the same event are correlated. No injuries/lineups or opening-line data are included. Results include overtime as the NBA market sample settles.",
      "limitations":["Partial second-half 2025-26 sample only (963 games).",
        "The score model is trained only before the first sample date and is not recalibrated on test outcomes.",
        "Bookmaker rows are correlated; confidence intervals must cluster by event before statistical claims.",
        "No production recommendation gate or stake sizing is applied."]}
    (ODDS_DIR/"nba-model-odds-backtest-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
