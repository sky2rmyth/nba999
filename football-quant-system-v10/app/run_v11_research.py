"""Paired chronological comparison: V10 Dixon-Coles vs V11 time-decayed bivariate Poisson."""
from __future__ import annotations
import csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from app.history import fit_football_history
from app.score_model import estimate_goal_parameters
from app.market_simulation import score_matrix
from app.v11_research import fit_time_weighted_strengths, dynamic_goal_rates, bivariate_poisson_matrix

ROOT=Path(__file__).resolve().parents[1]
TEST_START="2023-07-01"


def _probabilities(matrix):
    n=len(matrix)
    home=sum(matrix[i][j] for i in range(n) for j in range(n) if i>j)
    draw=sum(matrix[i][i] for i in range(n))
    away=sum(matrix[i][j] for i in range(n) for j in range(n) if i<j)
    total=home+draw+away
    return [home/total,draw/total,away/total]


def _metrics(records):
    if not records:
        return {"n":0,"accuracy":None,"brier":None,"log_loss":None,"rps":None}
    n=len(records)
    return {"n":n,"accuracy":sum(x["hit"] for x in records)/n,
            "brier":sum(x["brier"] for x in records)/n,
            "log_loss":sum(x["log_loss"] for x in records)/n,
            "rps":sum(x["rps"] for x in records)/n}


def _record(probabilities, actual):
    p=[max(min(float(x),1-1e-15),1e-15) for x in probabilities]
    cp=cy=0.0; rps=0.0
    for i in range(2):
        cp+=p[i]; cy+=float(actual<=i); rps+=(cp-cy)**2
    return {"hit":int(max(range(3),key=lambda i:p[i])==actual),
            "brier":sum((p[i]-int(i==actual))**2 for i in range(3)),
            "log_loss":-math.log(p[actual]),"rps":rps/2}


def _paired_bootstrap(deltas, seed=20261219, iterations=2000):
    values=np.asarray(deltas,dtype=float)
    if len(values)<30:
        return {"n":int(len(values)),"mean":float(values.mean()) if len(values) else None,
                "ci_95":None,"status":"INSUFFICIENT_SAMPLE"}
    rng=np.random.default_rng(seed)
    indices=rng.integers(0,len(values),size=(iterations,len(values)))
    means=values[indices].mean(axis=1)
    return {"n":int(len(values)),"mean":float(values.mean()),
            "ci_95":[float(np.quantile(means,0.025)),float(np.quantile(means,0.975))],
            "interpretation":"negative candidate-minus-baseline log loss favors V11; interval crossing zero is inconclusive"}


def _load():
    files=sorted(ROOT.glob("data/openfootball-results-*.csv"))
    rows=[]; seen=set()
    for path in files:
        with path.open(newline="",encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("source_id")!="openfootball_football_json_cc0":
                    continue
                if row.get("competition_id") not in {"ENG_PL","GER_BUNDESLIGA","ESP_LALIGA","ITA_SERIE_A","FRA_LIGUE_1"}:
                    continue
                if row.get("home_score") is None or row.get("away_score") is None or row["home_score"]=="" or row["away_score"]=="":
                    continue
                if row["event_id"] in seen: continue
                seen.add(row["event_id"])
                row["home_score"]=int(row["home_score"]); row["away_score"]=int(row["away_score"])
                row["sport"]="football"; rows.append(row)
    return sorted(rows,key=lambda x:(x["competition_id"],x["event_time"],x["event_id"]))


def run():
    all_rows=_load()
    if not all_rows: raise RuntimeError("No authorized OpenFootball CC0 result rows found")
    by_comp=defaultdict(list)
    for row in all_rows: by_comp[row["competition_id"]].append(row)
    report={"track":"FOOTBALL-V11-EXPERIMENTAL","source":"OpenFootball CC0",
            "test_start":TEST_START,"time_policy":"date-batched expanding walk-forward; all matches on a date share only pre-date history",
            "baseline":"V10 all-history attack/defence + Dixon-Coles score matrix",
            "candidate":"V11 180-day half-life weighted attack/defence + bivariate Poisson shared component=5% of smaller goal rate",
            "tuning_policy":"fixed research settings; no tuning on test dates",
            "competitions":{}}
    overall_deltas=[]
    for competition,games in sorted(by_comp.items()):
        by_day=defaultdict(list)
        for game in games: by_day[game["event_time"][:10]].append(game)
        history=[]; baseline_records=[]; candidate_records=[]; skipped=0
        paired_deltas=[]; period_records=defaultdict(lambda:{"baseline":[],"candidate":[]})
        for day in sorted(by_day):
            day_games=by_day[day]
            if day < TEST_START:
                history.extend(day_games); continue
            as_of=day+"T00:00:00+00:00"
            try:
                base=fit_football_history(history,as_of,min_team_games=5)
                dynamic=fit_time_weighted_strengths(history,as_of,half_life_days=180,min_team_games=5)
            except ValueError:
                skipped+=len(day_games); history.extend(day_games); continue
            predictions=[]
            for game in day_games:
                home,away=game["home_team"],game["away_team"]
                if home not in base["profiles"] or away not in base["profiles"] or home not in dynamic["profiles"] or away not in dynamic["profiles"]:
                    skipped+=1; continue
                base_params=estimate_goal_parameters(base["profiles"][home],base["profiles"][away],
                    league_home_goals=base["league_home_goals"],league_away_goals=base["league_away_goals"],home_advantage=1.0)
                base_probs=_probabilities(score_matrix(base_params))
                lh,la=dynamic_goal_rates(home,away,dynamic,shrinkage_games=8.0,home_advantage=1.0)
                shared=0.05*min(lh,la)
                candidate_probs=_probabilities(bivariate_poisson_matrix(lh,la,shared_lambda=shared,max_goals=12))
                hs,aws=game["home_score"],game["away_score"]
                actual=0 if hs>aws else 1 if hs==aws else 2
                predictions.append((base_probs,candidate_probs,actual,day[:4]))
            for base_probs,candidate_probs,actual,year in predictions:
                br,cr=_record(base_probs,actual),_record(candidate_probs,actual)
                baseline_records.append(br); candidate_records.append(cr)
                period_records[year]["baseline"].append(br); period_records[year]["candidate"].append(cr)
                paired_deltas.append(cr["log_loss"]-br["log_loss"])
            history.extend(day_games)
        overall_deltas.extend(paired_deltas)
        report["competitions"][competition]={
            "historical_matches":len(games),"baseline":_metrics(baseline_records),
            "candidate":_metrics(candidate_records),"skipped_test_rows":skipped,
            "by_test_calendar_year":{year:{"baseline":_metrics(v["baseline"]),"candidate":_metrics(v["candidate"])}
                                     for year,v in sorted(period_records.items())},
            "paired_log_loss_bootstrap_candidate_minus_baseline":_paired_bootstrap(paired_deltas),
        }
    base_all=[x["baseline"] for x in report["competitions"].values()]
    cand_all=[x["candidate"] for x in report["competitions"].values()]
    def aggregate(rows):
        n=sum(x["n"] for x in rows)
        if not n:return {"n":0}
        return {metric:sum(x[metric]*x["n"] for x in rows if x.get(metric) is not None)/n
                for metric in ("accuracy","brier","log_loss","rps")} | {"n":n}
    report["overall"]={"baseline":aggregate(base_all),"candidate":aggregate(cand_all),
                       "paired_log_loss_bootstrap_candidate_minus_baseline":_paired_bootstrap(overall_deltas)}
    report["promotion_status"]="NOT_PROMOTED: bootstrap and calendar-year stability are diagnostics, not proof of betting edge; require calibration and real-market validation"
    output=ROOT/"data"/"training"/"v11-walk-forward-report.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__=="__main__":
    run()
