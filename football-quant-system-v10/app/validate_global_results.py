#!/usr/bin/env python3
"""Validate and canonicalize the free global football results corpus.

No fuzzy team matching. Provider IDs are namespaced by source. Date-only rows
remain date-only; midnight UTC is a marker, never treated as kickoff time.
"""
from __future__ import annotations
import hashlib, json, re, unicodedata
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/"data"/"global_acquired"/"football-global-results.csv.gz"
OUT=ROOT/"data"/"global_validated"
OUT.mkdir(parents=True,exist_ok=True)

def norm(v):
    if pd.isna(v): return ""
    s=unicodedata.normalize("NFKC",str(v)).casefold().strip()
    return re.sub(r"\s+"," ",s)

def source_competition_id(row):
    source=row["source_id"]
    if source=="world_football_database":
        cid=norm(row.get("competition_id"))
        return f"WFD:{cid}" if cid else ""
    if source=="schochastics_football_data":
        comp=norm(row.get("competition"))
        level=norm(row.get("competition_level"))
        continent=norm(row.get("competition_continent"))
        if not comp: return ""
        return "SCH:"+":".join(x for x in (level,continent,comp) if x)
    return ""

def validate_frame(df):
    rows=[]
    for _,r in df.iterrows():
        source=str(r.get("source_id") or "")
        date=pd.to_datetime(r.get("date"),errors="coerce")
        home="" if pd.isna(r.get("home_team")) else str(r.get("home_team")).strip()
        away="" if pd.isna(r.get("away_team")) else str(r.get("away_team")).strip()
        comp=source_competition_id(r)
        try:
            hg=int(r.get("home_goals")); ag=int(r.get("away_goals"))
            score_ok=hg>=0 and ag>=0 and float(r.get("home_goals"))==hg and float(r.get("away_goals"))==ag
        except (TypeError,ValueError,OverflowError):
            hg=ag=None; score_ok=False
        reasons=[]
        if pd.isna(date): reasons.append("INVALID_DATE")
        if not comp: reasons.append("MISSING_COMPETITION_ID")
        if not home: reasons.append("MISSING_HOME_TEAM")
        if not away: reasons.append("MISSING_AWAY_TEAM")
        if not score_ok: reasons.append("INVALID_SCORE")
        # Explicitly preserve result scope. schochastics codebook: F=90', E=ET, P=pens.
        ft=norm(r.get("full_time"))
        if source=="schochastics_football_data":
            scope={"f":"REGULATION_90","e":"EXTRA_TIME","p":"PENALTY_SHOOTOUT"}.get(ft,"UNKNOWN")
        else:
            has_pen=not pd.isna(r.get("pen_home")) or not pd.isna(r.get("pen_away"))
            scope="PENALTY_SHOOTOUT" if has_pen else "FINAL_SCORE_SCOPE_UNVERIFIED"
        home_id="" if pd.isna(r.get("home_team_id")) else str(r.get("home_team_id")).strip()
        away_id="" if pd.isna(r.get("away_team_id")) else str(r.get("away_team_id")).strip()
        event_id=f"{source}:{r.get('source_row_id')}"
        rec={
            "event_id":event_id,"date":"" if pd.isna(date) else date.strftime("%Y-%m-%d"),
            "time_precision":"DATE_ONLY","competition_id":comp,
            "competition_raw":None if pd.isna(r.get("competition")) else str(r.get("competition")),
            "competition_level":None if pd.isna(r.get("competition_level")) else str(r.get("competition_level")),
            "competition_continent":None if pd.isna(r.get("competition_continent")) else str(r.get("competition_continent")),
            "country":None if pd.isna(r.get("country")) else str(r.get("country")),
            "season":None if pd.isna(r.get("season")) else str(r.get("season")),
            "stage":None if pd.isna(r.get("round")) else str(r.get("round")),
            "home_team":home,"away_team":away,
            "home_team_id":f"{source}:{home_id}" if home_id else "",
            "away_team_id":f"{source}:{away_id}" if away_id else "",
            "home_goals":hg,"away_goals":ag,
            "half_home_goals":None if pd.isna(r.get("ht_home_goals")) else int(r.get("ht_home_goals")),
            "half_away_goals":None if pd.isna(r.get("ht_away_goals")) else int(r.get("ht_away_goals")),
            "pen_home":None if pd.isna(r.get("pen_home")) else int(r.get("pen_home")),
            "pen_away":None if pd.isna(r.get("pen_away")) else int(r.get("pen_away")),
            "result_scope":scope,
            "source_id":source,"source_license":r.get("source_license"),
            "source_url":r.get("source_url"),"source_row_id":str(r.get("source_row_id")),
            "upstream_source":None if pd.isna(r.get("upstream_source")) else str(r.get("upstream_source")),
            "upstream_source_url":None if pd.isna(r.get("upstream_source_url")) else str(r.get("upstream_source_url")),
            "upstream_license":None if pd.isna(r.get("upstream_licence")) else str(r.get("upstream_licence")),
            "quality_status":"ACCEPTED" if not reasons else "QUARANTINE",
            "quality_reasons":";".join(reasons),
        }
        rows.append(rec)
    out=pd.DataFrame(rows)
    # Duplicate detection only inside a source. Cross-source names are not assumed to
    # identify the same clubs; source-specific IDs and provenance remain intact.
    key=["source_id","competition_id","date","home_team","away_team","home_goals","away_goals"]
    dup=out.duplicated(key,keep="first")
    out.loc[dup,"quality_status"]="QUARANTINE"
    out.loc[dup,"quality_reasons"]=out.loc[dup,"quality_reasons"].apply(lambda x:(x+";" if x else "")+"DUPLICATE_WITHIN_SOURCE")
    return out

def main():
    if not IN.exists(): raise FileNotFoundError(f"Missing acquired dataset: {IN}")
    raw=pd.read_csv(IN,compression="gzip",low_memory=False)
    canonical=validate_frame(raw)
    good=canonical[canonical.quality_status=="ACCEPTED"].copy()
    bad=canonical[canonical.quality_status!="ACCEPTED"].copy()
    good.to_csv(OUT/"matches-global-canonical.csv.gz",index=False,compression="gzip")
    bad.to_csv(OUT/"matches-global-quarantine.csv.gz",index=False,compression="gzip")
    # Separate training eligibility from raw accepted rows. Only verified regulation-time
    # results are eligible for a 90-minute 1X2 label; all accepted records remain useful
    # for provenance, team history diagnostics and future competition-specific policies.
    report={
      "validated_at_utc":datetime.now(timezone.utc).isoformat(),
      "input_rows":int(len(raw)),"accepted_rows":int(len(good)),"quarantined_rows":int(len(bad)),
      "quarantine_reasons":{str(k):int(v) for k,v in bad.quality_reasons.str.split(";").explode().value_counts().items() if k},
      "accepted_by_source":{str(k):int(v) for k,v in good.source_id.value_counts().items()},
      "unique_competition_ids":int(good.competition_id.nunique()),
      "date_min":str(good.date.min()) if len(good) else None,
      "date_max":str(good.date.max()) if len(good) else None,
      "result_scope_counts":{str(k):int(v) for k,v in good.result_scope.value_counts(dropna=False).items()},
      "regulation_90_eligible":int((good.result_scope=="REGULATION_90").sum()),
      "team_ids_available_home":int((good.home_team_id!="").sum()),
      "team_ids_available_away":int((good.away_team_id!="").sum()),
      "training_policy":"No model fitting in this validation step. 90-minute 1X2 labels require REGULATION_90. Unknown result scope, ET and shootouts must not be treated as 90-minute outcomes. Date-only data is never a true kickoff timestamp.",
      "outputs":["matches-global-canonical.csv.gz","matches-global-quarantine.csv.gz"]
    }
    (OUT/"validation-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report

if __name__=="__main__": main()
