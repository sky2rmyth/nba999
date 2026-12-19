"""Auditable V11 shadow learner for archived match feedback; never mutates production models."""
from __future__ import annotations
import argparse, json, math
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
SPORT="nba"
ROOT=Path(__file__).resolve().parents[1]
TRAINING=ROOT/"data"/"training"
VALID={"win","loss","push","half_win","half_loss"}

def read_jsonl(path):
    if not path.exists(): return []
    out=[]
    for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if line.strip():
            try: out.append(json.loads(line))
            except json.JSONDecodeError as e: raise ValueError(f"{path}:{n}: {e}") from e
    return out

def settle(market, selection, line, score):
    h,a=float(score["home"]),float(score["away"])
    if market in {"1x2","moneyline"}:
        actual="HOME" if h>a else "AWAY" if a>h else "DRAW"
        return "win" if selection==actual else "loss"
    if line is None: return None
    line=float(line)
    if market=="total":
        v=h+a-line
        return "push" if abs(v)<1e-9 else ("win" if ((v>0)==(selection=="OVER")) else "loss")
    if market not in {"spread","asian_handicap"}: return None
    parts=(line,)
    if abs(line*2-round(line*2))>1e-9:
        if abs(line*4-round(line*4))>1e-9: raise ValueError("line must use 0.25 increments")
        parts=(math.floor(line*2)/2,math.ceil(line*2)/2)
    outcomes=[]
    for part in parts:
        v=h+part-a
        outcomes.append("push" if abs(v)<1e-9 else ("win" if ((v>0)==(selection=="HOME")) else "loss"))
    if all(x=="win" for x in outcomes): return "win"
    if all(x=="loss" for x in outcomes): return "loss"
    if all(x=="push" for x in outcomes): return "push"
    if "win" in outcomes and "push" in outcomes and "loss" not in outcomes: return "half_win"
    if "loss" in outcomes and "push" in outcomes and "win" not in outcomes: return "half_loss"
    return "push"

def wilson(w,l):
    n=w+l
    if not n:return None
    z=1.959963984540054;p=w/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d;half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return [round(max(0,c-half),6),round(min(1,c+half),6)]

def build_report(day):
    date.fromisoformat(day)
    fp=TRAINING/f"analysis-feedback-{day}.jsonl"
    ap=TRAINING/f"error-analysis-{day}.jsonl"
    matches,audits=read_jsonl(fp),read_jsonl(ap)
    result_path=TRAINING.parent/"results"/f"{day}.json"
    result_doc=json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    result_rows=result_doc.get("results",[])
    result_map={str(x.get("match_id") or x.get("match_number")):x for x in result_rows
                if x.get("status")=="final" and x.get("final_score")}
    roles=Counter(); latest={};dupes=0
    for match in matches:
        roles[match.get("training_role","unspecified")]+=1
        event=str(match.get("match_id") or match.get("event_id") or (match.get("home_team","")+"|"+match.get("away_team","")))
        for pick in match.get("markets",[]):
            market=pick.get("market")
            if not market:continue
            key=(event,market)
            if key in latest:dupes+=1
            latest[key]=(match,pick)
    stats=defaultdict(lambda:Counter())
    rows=[];labels=0;production_probs=0
    for (event,market),(match,pick) in sorted(latest.items()):
        s=stats[market];sel=str(pick.get("selection","")).upper()
        archived_score=match.get("final_score")
        result_key=str(match.get("match_id") or match.get("match_number") or event)
        official=result_map.get(result_key)
        official_score=official.get("final_score") if official else None
        score=official_score or archived_score
        score_conflict=bool(official_score and archived_score and
                            (float(official_score["home"])!=float(archived_score["home"]) or
                             float(official_score["away"])!=float(archived_score["away"])))
        line=pick.get("line");recorded=pick.get("settlement")
        computed=None;reason=None
        if score_conflict: reason="archived_vs_official_score_mismatch";s["score_conflict"]+=1
        elif not score or score.get("home") is None or score.get("away") is None: reason="missing_final_score";s["missing_score"]+=1
        elif market in {"spread","total","asian_handicap"} and line is None: reason="missing_frozen_line";s["missing_line"]+=1
        else:
            computed=settle(market,sel,line,score)
            if computed not in VALID:reason="unsupported_market_or_selection"
            else:
                s["recomputed"]+=1
                mismatch=bool(recorded in VALID and recorded!=computed)
                if mismatch:
                    s["recorded_mismatch"]+=1
                    s["settlement_engine_regression_case"]+=1
                # The frozen-line recomputation is the canonical label. Preserve and flag
                # a stale/incorrect recorded settlement instead of discarding a valid label.
                labels+=1;s[computed]+=1
                if not official:s["unverified"]+=1
                else:s["official_result_verified"]+=1
                if pick.get("official_decision")=="RECOMMEND" or match.get("official_decision")=="RECOMMEND":s["official_recommend"]+=1
        prob=pick.get("diagnostic_probability")
        if prob is not None:s["diagnostic_probability_only"]+=1
        source=match.get("probability_source","")
        eligible=bool(prob is not None and match.get("production_model_fit_eligible") is True and source in {"production_pipeline","production_calibrated"} and not reason and computed in {"win","loss"})
        production_probs+=int(eligible)
        rows.append({"event_id":event,"market":market,"selection":sel,"line":line,"recorded_settlement":recorded,
          "recomputed_settlement":computed,"official_decision":pick.get("official_decision",match.get("official_decision")),
          "probability_source":source or ("diagnostic_only" if prob is not None else "missing"),
          "production_probability_eligible":eligible,"shadow_direction_eligible":bool(computed in VALID and not reason),
          "exclusion_reason":reason,"recorded_settlement_mismatch":bool(recorded in VALID and computed in VALID and recorded!=computed),
          "result_verified":bool(official and not score_conflict),
          "result_source":official.get("result_source") if official else None,
          "source_prediction_ids":match.get("source_prediction_ids",[])})
    markets={}
    for market,c in sorted(stats.items()):
        w=c["win"]+c["half_win"];l=c["loss"]+c["half_loss"];n=w+l
        markets[market]={**dict(c),"decisive_count":n,"directional_win_rate":round(w/n,6) if n else None,
          "wilson_95":wilson(w,l),"shadow_beta_prior":{"alpha":1+w,"beta":1+l,"mean":round((1+w)/(2+n),6)},
          "production_calibration_eligible_count":0}
    return {"schema_version":"v11-feedback-shadow-1.0","sport":SPORT,"sample_date":day,
      "generated_at_utc":datetime.now(timezone.utc).isoformat(),"source_files":{"feedback":fp.name,"error_analysis":ap.name},
      "input_match_rows":len(matches),"input_error_audit_rows":len(audits),"official_result_rows_joined":len(result_map),"training_role_counts":dict(roles),
      "unique_event_market_rows":len(latest),"duplicate_event_market_rows_removed":dupes,"recomputed_labeled_rows":labels,
      "production_probability_eligible_rows":production_probs,"markets":markets,"rows":rows,
      "candidate":{"type":"beta_binomial_market_direction_shadow_prior","status":"SHADOW_ONLY_NOT_PROMOTED",
        "description":"Diagnostic prior from reconciled direction outcomes; not a score/goal estimator or calibrated probability model.",
        "promotion_blockers":["single-day small sample","unverified or conflicting final scores are excluded from verified labels",
          "manual/preliminary probabilities are not production probabilities","no complete odds/price snapshots for ROI or no-vig comparison"]},
      "leakage_controls":{"event_date_batch_isolated":True,"same_day_score_features_used":False,
        "future_scores_used_only_as_labels":True,"production_models_modified":False}}

def main():
    p=argparse.ArgumentParser();p.add_argument("--date",default=(date.today()-timedelta(days=1)).isoformat());p.add_argument("--output")
    a=p.parse_args();r=build_report(a.date)
    out=Path(a.output) if a.output else TRAINING/f"v11-feedback-shadow-{a.date}.json"
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:r[k] for k in ("sport","sample_date","input_match_rows","unique_event_market_rows","duplicate_event_market_rows_removed","recomputed_labeled_rows","production_probability_eligible_rows","markets","candidate")},ensure_ascii=False,indent=2))
    print("REPORT="+str(out))
if __name__=="__main__":main()
