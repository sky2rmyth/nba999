"""Reproducible expanding-window training and backtest for Football V10.

Uses only completed CC0 OpenFootball results. Date-only source records are stored at
00:00 UTC as a date marker; all matches on the same calendar date are excluded from
one another's pre-match history to prevent within-day leakage.
"""
from __future__ import annotations
import csv, glob, hashlib, json, math
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from .history import fit_football_history
from .score_model import estimate_goal_parameters
from .market_simulation import score_matrix

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TEST_START = "2023-07-01T00:00:00+00:00"
MODEL_VERSION = "FOOTBALL-V10.2-CC0-EXPANDING"


def load_results():
    rows, seen = [], set()
    for path in sorted(glob.glob(str(DATA_DIR / "openfootball-results-*.csv"))):
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("source_id") != "openfootball_football_json_cc0":
                    continue
                if r.get("competition_id") not in {"ENG_PL","GER_BUNDESLIGA","ESP_LALIGA","ITA_SERIE_A","FRA_LIGUE_1"}:
                    continue
                if not r.get("home_score") or not r.get("away_score"):
                    continue
                event_id=r["event_id"]
                if event_id in seen:
                    continue
                seen.add(event_id)
                r["home_score"],r["away_score"]=int(r["home_score"]),int(r["away_score"])
                r["sport"]="football"
                rows.append(r)
    return sorted(rows,key=lambda x:(x["event_time"],x["competition_id"],x["event_id"]))


def probabilities(matrix):
    n=matrix.shape[0]
    home=sum(matrix[i,j] for i in range(n) for j in range(n) if i>j)
    draw=sum(matrix[i,i] for i in range(n))
    away=sum(matrix[i,j] for i in range(n) for j in range(n) if i<j)
    over=sum(matrix[i,j] for i in range(n) for j in range(n) if i+j>2.5)
    under=1.0-over
    btts=sum(matrix[i,j] for i in range(1,n) for j in range(1,n))
    return [float(home),float(draw),float(away)],float(over),float(under),float(btts)


def score_bucket(records):
    if not records:
        return {"n":0,"hit_rate":None,"brier":None,"log_loss":None}
    n=len(records)
    hit=sum(x["hit"] for x in records)/n
    brier=sum(x["brier"] for x in records)/n
    ll=sum(x["log_loss"] for x in records)/n
    return {"n":n,"hit_rate":hit,"brier":brier,"log_loss":ll}


def external_market_benchmark():
    path=DATA_DIR/"tipsaudit-1x2-public-ccby.csv"
    if not path.exists():
        return {"n":0,"note":"TipsAudit dataset unavailable"}
    records=[]
    with path.open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("void_reason") or r.get("result") not in {"1","X","2"}:
                continue
            if r.get("teams_reversed_after_logging")=="1":
                continue
            try:
                p=[float(r["fair_prob_home"]),float(r["fair_prob_draw"]),float(r["fair_prob_away"])]
                if any(x<=0 or x>=1 for x in p) or abs(sum(p)-1)>.005:
                    continue
                actual={"1":0,"X":1,"2":2}[r["result"]]
                records.append({"hit":int(max(range(3),key=lambda i:p[i])==actual),
                    "brier":sum((p[i]-int(i==actual))**2 for i in range(3)),
                    "log_loss":-math.log(max(min(p[actual],1-1e-15),1e-15))})
            except (KeyError,ValueError):
                continue
    result=score_bucket(records)
    result["note"]="Separate external market-probability benchmark; not the V10 model and not same-period paired evaluation"
    return result


def run_training():
    rows=load_results()
    if not rows:
        raise RuntimeError("No OpenFootball result rows found")
    by_comp=defaultdict(list)
    for r in rows: by_comp[r["competition_id"]].append(r)
    per_comp={}
    all_1x2=[]; all_total=[]; all_btts=[]\n    all_base_1x2=[]; all_base_total=[]; all_base_btts=[]
    skipped={}
    for comp, games in sorted(by_comp.items()):
        games.sort(key=lambda x:x["event_time"])
        test=[g for g in games if g["event_time"]>=TEST_START]
        hist=[]; one=[]; totals=[]; btts_rows=[]\n        base_one=[]; base_totals=[]; base_btts=[]; skip=0
        for game in games:
            if game["event_time"]<TEST_START:
                hist.append(game); continue
            try:
                fitted=fit_football_history(hist,game["event_time"],min_team_games=5)
                if game["home_team"] not in fitted["profiles"] or game["away_team"] not in fitted["profiles"]:
                    raise ValueError("team profile not ready")
                params=estimate_goal_parameters(
                    fitted["profiles"][game["home_team"]],fitted["profiles"][game["away_team"]],
                    league_home_goals=fitted["league_home_goals"],
                    league_away_goals=fitted["league_away_goals"],home_advantage=1.0)
                p1x2,p_over,p_under,p_btts=probabilities(score_matrix(params))
                actual=0 if game["home_score"]>game["away_score"] else 1 if game["home_score"]==game["away_score"] else 2
                p_actual=max(min(p1x2[actual],1-1e-15),1e-15)
                one.append({"hit":int(max(range(3),key=lambda i:p1x2[i])==actual),
                    "brier":sum((p1x2[i]-int(i==actual))**2 for i in range(3)),
                    "log_loss":-math.log(p_actual)})
                actual_over=int(game["home_score"]+game["away_score"]>2.5)\n                if pre:\n                    base_totals.append({"hit":int((bo>=.5)==bool(actual_over)),\n                        "brier":(bo-actual_over)**2+(1-bo-(1-actual_over))**2,\n                        "log_loss":-math.log(max(min(bo if actual_over else 1-bo,1-1e-15),1e-15))})
                po=p_over if actual_over else p_under
                totals.append({"hit":int((p_over>=.5)==bool(actual_over)),
                    "brier":(p_over-actual_over)**2+(p_under-(1-actual_over))**2,
                    "log_loss":-math.log(max(min(po,1-1e-15),1e-15))})
                actual_btts=int(game["home_score"]>0 and game["away_score"]>0)\n                if pre:\n                    base_btts.append({"hit":int((bb>=.5)==bool(actual_btts)),\n                        "brier":(bb-actual_btts)**2+(1-bb-(1-actual_btts))**2,\n                        "log_loss":-math.log(max(min(bb if actual_btts else 1-bb,1-1e-15),1e-15))})
                pb=p_btts if actual_btts else 1-p_btts
                btts_rows.append({"hit":int((p_btts>=.5)==bool(actual_btts)),
                    "brier":(p_btts-actual_btts)**2+(1-p_btts-(1-actual_btts))**2,
                    "log_loss":-math.log(max(min(pb,1-1e-15),1e-15))})
            except (ValueError,KeyError):
                skip+=1
            hist.append(game)
        per_comp[comp]={"historical_rows":len(games),"test_rows":len(test),
            "skipped_test_rows":skip,"1x2":score_bucket(one),
            "over_under_2_5":score_bucket(totals),"btts":score_bucket(btts_rows)}
        all_1x2.extend(one); all_total.extend(totals); all_btts.extend(btts_rows)
    artifacts={}
    for comp,games in sorted(by_comp.items()):
        last=datetime.fromisoformat(games[-1]["event_time"].replace("Z","+00:00"))+timedelta(days=1)
        fitted=fit_football_history(games,last.isoformat(),min_team_games=5)
        artifacts[comp]={"league_home_goals":fitted["league_home_goals"],
            "league_away_goals":fitted["league_away_goals"],
            "training_match_count":fitted["historical_game_count"],
            "as_of":fitted["as_of"],
            "teams":{name:profile.__dict__ for name,profile in fitted["profiles"].items()}}
    source_files=sorted(Path(DATA_DIR).glob("openfootball-results-*.csv"))
    digest=hashlib.sha256()
    for p in source_files: digest.update(p.read_bytes())
    report={"model_version":MODEL_VERSION,"trained_at":datetime.now(timezone.utc).isoformat(),
        "data_source":"OpenFootball football.json, CC0 public domain",
        "data_sha256":digest.hexdigest(),"source_files":[p.name for p in source_files],
        "total_matches":len(rows),"competitions":sorted(by_comp),
        "train_test_protocol":"expanding chronological walk-forward; test from 2023-07-01; same-day games excluded from history",
        "date_precision":"source provides calendar date; 00:00 UTC is a date marker, not asserted kickoff time",
        "overall":{"1x2":score_bucket(all_1x2),"over_under_2_5":score_bucket(all_total),
                   "btts":score_bucket(all_btts)},
        "per_competition":per_comp,
        "market_coverage":{"1x2":"score-derived probabilities evaluated on results",
            "over_under_2_5":"score-derived probabilities evaluated on results",
            "btts":"score-derived probabilities evaluated on results",
            "asian_handicap":"NOT_VALIDATED: no historical handicap lines in this dataset",
            "odds_ev_roi_clv":"NOT_VALIDATED: no historical bookmaker odds in this dataset"}}
    out=DATA_DIR/"trained-model-v10.2.json"
    out.write_text(json.dumps({"metadata":report,"competition_models":artifacts},ensure_ascii=False,indent=2),encoding="utf-8")
    (DATA_DIR/"training-report-v10.2.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__=="__main__":
    run_training()
