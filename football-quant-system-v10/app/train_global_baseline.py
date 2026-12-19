#!/usr/bin/env python3
"""Chronological global football benchmark using regulation-time results only.

This is an initial per-competition rolling attack/defence Poisson baseline.
It is not calibrated betting advice and has no AH/odds/ROI evaluation.
"""
from __future__ import annotations
import json, math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"global_validated"
INPUT=DATA/"matches-global-canonical.csv.gz"
OUT=DATA
MODEL_VERSION="FOOTBALL-GLOBAL-POISSON-BASELINE-1.0"
MIN_COMPETITION_ROWS=200
MIN_TEST_ROWS=30
PRIOR_GAMES=8.0
HALF_LIFE_DAYS=730.0
MAX_GOALS=12

def poisson(lam):
    p=[math.exp(-lam)]
    for k in range(1,MAX_GOALS+1): p.append(p[-1]*lam/k)
    s=sum(p)
    return [x/s for x in p]

def probabilities(lh,la):
    h=poisson(lh); a=poisson(la)
    ph=sum(h[i]*sum(a[:i]) for i in range(1,len(h)))
    pd=sum(h[i]*a[i] for i in range(len(h)))
    pa=sum(a[i]*sum(h[:i]) for i in range(1,len(a)))
    p_over=1-(h[0]*(a[0]+a[1]+a[2])+h[1]*(a[0]+a[1])+h[2]*a[0])
    total=ph+pd+pa
    return [ph/total,pd/total,pa/total],max(0.0,min(1.0,p_over))

def wilson(wins,n,z=1.96):
    if n<=0: return [None,None]
    p=wins/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [center-half,center+half]

def new_team():
    return {"hgf":0.0,"hga":0.0,"hn":0.0,"agf":0.0,"aga":0.0,"an":0.0,"last":None}

def decay_team(t,day):
    if t["last"] is not None:
        days=max(0,(day-t["last"]).days)
        factor=math.exp(-math.log(2)*days/HALF_LIFE_DAYS)
        for k in ("hgf","hga","hn","agf","aga","an"): t[k]*=factor
    t["last"]=day

def new_acc():
    return {"n":0,"hits":0,"brier":0.0,"logloss":0.0,"over_n":0,"over_hits":0,"over_brier":0.0,"over_logloss":0.0}

def add_metrics(acc,p1x2,p_over,actual,actual_over):
    pick=max(range(3),key=lambda i:p1x2[i])
    acc["n"]+=1; acc["hits"]+=int(pick==actual)
    acc["brier"]+=sum((p1x2[i]-int(i==actual))**2 for i in range(3))
    acc["logloss"]-=math.log(max(1e-15,p1x2[actual]))
    chosen_over=p_over>=0.5
    acc["over_n"]+=1; acc["over_hits"]+=int(chosen_over==bool(actual_over))
    acc["over_brier"]+=(p_over-actual_over)**2
    acc["over_logloss"]-=math.log(max(1e-15,p_over if actual_over else 1-p_over))

def finish_metrics(acc):
    n=acc["n"]
    return {
      "n":n,"1x2_hit_rate":acc["hits"]/n if n else None,
      "1x2_wilson_95":wilson(acc["hits"],n),
      "1x2_brier":acc["brier"]/n if n else None,
      "1x2_log_loss":acc["logloss"]/n if n else None,
      "over_under_2_5":{"n":acc["over_n"],
        "hit_rate":acc["over_hits"]/acc["over_n"] if acc["over_n"] else None,
        "wilson_95":wilson(acc["over_hits"],acc["over_n"]),
        "brier":acc["over_brier"]/acc["over_n"] if acc["over_n"] else None,
        "log_loss":acc["over_logloss"]/acc["over_n"] if acc["over_n"] else None}
    }

def run():
    if not INPUT.exists(): raise FileNotFoundError(f"Run app/validate_global_results.py first: {INPUT}")
    df=pd.read_csv(INPUT,compression="gzip",low_memory=False)
    df=df[(df.result_scope=="REGULATION_90") & (df.source_id=="schochastics_football_data")].copy()
    df=df.dropna(subset=["date","competition_id","home_goals","away_goals"])
    df["date"]=pd.to_datetime(df.date,errors="coerce")
    df=df.dropna(subset=["date"])
    df["home_key"]=df.home_team_id.where(df.home_team_id.fillna("").ne(""),"name:"+df.home_team.astype(str))
    df["away_key"]=df.away_team_id.where(df.away_team_id.fillna("").ne(""),"name:"+df.away_team.astype(str))
    df=df[df.home_key.ne(df.away_key)].sort_values(["competition_id","date","event_id"])
    overall_model=new_acc(); overall_base=new_acc()
    reports={}; model_states={}
    eligible_comps=0; evaluated_comps=0; skipped={}
    for comp,g in df.groupby("competition_id",sort=True):
        g=g.sort_values(["date","event_id"]).copy()
        dates=sorted(g.date.unique())
        if len(g)<MIN_COMPETITION_ROWS or len(dates)<20:
            skipped[str(comp)]={"rows":int(len(g)),"unique_dates":len(dates),"reason":"insufficient history"}
            continue
        cut=dates[max(1,min(len(dates)-1,int(len(dates)*0.8)))]
        model_acc=new_acc(); base_acc=new_acc()
        teams=defaultdict(new_team)
        # Decayed competition-level scoring and outcome frequencies.
        lh_sum=la_sum=draw_sum=home_sum=over_sum=0.0; league_n=0.0; last_day=None
        for day,day_games in g.groupby("date",sort=True):
            day=day.to_pydatetime()
            if last_day is not None:
                days=max(0,(day-last_day).days)
                factor=math.exp(-math.log(2)*days/HALF_LIFE_DAYS)
                lh_sum*=factor; la_sum*=factor; draw_sum*=factor; home_sum*=factor; over_sum*=factor; league_n*=factor
            last_day=day
            predictions=[]
            for r in day_games.itertuples(index=False):
                ht=teams[r.home_key]; at=teams[r.away_key]
                decay_team(ht,day); decay_team(at,day)
                league_home=(lh_sum+1.45*PRIOR_GAMES)/(league_n+PRIOR_GAMES)
                league_away=(la_sum+1.15*PRIOR_GAMES)/(league_n+PRIOR_GAMES)
                home_attack=(ht["hgf"]+league_home*PRIOR_GAMES)/(ht["hn"]+PRIOR_GAMES)
                away_defence=(at["aga"]+league_home*PRIOR_GAMES)/(at["an"]+PRIOR_GAMES)
                away_attack=(at["agf"]+league_away*PRIOR_GAMES)/(at["an"]+PRIOR_GAMES)
                home_defence=(ht["hga"]+league_away*PRIOR_GAMES)/(ht["hn"]+PRIOR_GAMES)
                lam_h=max(.05,league_home*(home_attack/league_home)*(away_defence/league_home))
                lam_a=max(.05,league_away*(away_attack/league_away)*(home_defence/league_away))
                p1x2,p_over=probabilities(lam_h,lam_a)
                # Pre-match frequency benchmark, using only earlier dates in this competition.
                bh=(home_sum+0.45*PRIOR_GAMES)/(league_n+PRIOR_GAMES)
                bd=(draw_sum+0.27*PRIOR_GAMES)/(league_n+PRIOR_GAMES)
                bo=(over_sum+0.50*PRIOR_GAMES)/(league_n+PRIOR_GAMES)
                probs_base=[bh,bd,max(.01,1-bh-bd)]
                z=sum(probs_base); probs_base=[x/z for x in probs_base]
                actual=0 if r.home_goals>r.away_goals else 1 if r.home_goals==r.away_goals else 2
                actual_over=int(r.home_goals+r.away_goals>2.5)
                if day>=cut:
                    add_metrics(model_acc,p1x2,p_over,actual,actual_over)
                    add_metrics(base_acc,probs_base,bo,actual,actual_over)
                predictions.append((r.home_key,r.away_key,float(r.home_goals),float(r.away_goals),actual,actual_over))
            # Update only after every match on the date has been predicted.
            for hk,ak,hg,ag,actual,actual_over in predictions:
                ht=teams[hk]; at=teams[ak]
                ht["hgf"]+=hg; ht["hga"]+=ag; ht["hn"]+=1
                at["agf"]+=ag; at["aga"]+=hg; at["an"]+=1
                lh_sum+=hg; la_sum+=ag; league_n+=1
                home_sum+=int(actual==0); draw_sum+=int(actual==1); over_sum+=actual_over
        eligible_comps+=1
        if model_acc["n"]>=MIN_TEST_ROWS:
            evaluated_comps+=1
            for key in ("n","hits","brier","logloss","over_n","over_hits","over_brier","over_logloss"):
                overall_model[key]+=model_acc[key]; overall_base[key]+=base_acc[key]
            reports[str(comp)]={
              "historical_regulation_matches":int(len(g)),"test_start_date":str(pd.Timestamp(cut).date()),
              "test":finish_metrics(model_acc),"frequency_baseline":finish_metrics(base_acc)}
        else:
            skipped[str(comp)]={"rows":int(len(g)),"test_rows":int(model_acc["n"]),"reason":"test window below minimum"}
        model_states[str(comp)]={
          "as_of":str(pd.Timestamp(g.date.max()).date()),
          "team_count":len(teams),"teams":{
            k:{x:round(v[x],6) if isinstance(v[x],float) else v[x] for x in ("hgf","hga","hn","agf","aga","an")}
            for k,v in teams.items()},
          "league_home_goals_smoothed":(lh_sum+1.45*PRIOR_GAMES)/(league_n+PRIOR_GAMES),
          "league_away_goals_smoothed":(la_sum+1.15*PRIOR_GAMES)/(league_n+PRIOR_GAMES)}
    report={
      "model_version":MODEL_VERSION,"trained_at_utc":datetime.now(timezone.utc).isoformat(),
      "dataset":"schochastics/football-data ODC-By; regulation-time rows only (full_time=F)",
      "eligible_rows":int(len(df)),"eligible_competitions":eligible_comps,
      "evaluated_competitions":evaluated_comps,"skipped_competitions":len(skipped),
      "protocol":"Per-competition chronological 80/20 date split; predictions for all same-day matches are made before any same-day results update team state; 2-year exponential half-life; no cross-competition parameter pooling.",
      "features":"Past home/away goals for and against with competition-specific shrinkage; no post-kickoff fields.",
      "markets":{
        "1x2":"Evaluated on verified regulation-time result labels.",
        "over_under_2_5":"Score-derived probability, evaluated on verified regulation-time totals.",
        "asian_handicap":"NOT_EVALUATED: no historical AH lines.",
        "odds_roi_clv":"NOT_EVALUATED: no historical bookmaker odds."
      },
      "overall_model":finish_metrics(overall_model),
      "overall_frequency_baseline":finish_metrics(overall_base),
      "per_competition":reports,"skipped_competitions_detail":skipped
    }
    (OUT/"global-walkforward-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT/"global-model-v1.json").write_text(json.dumps({"metadata":report,"competition_states":model_states},ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report

if __name__=="__main__": run()
