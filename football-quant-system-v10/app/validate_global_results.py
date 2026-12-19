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
    return re.sub(r"[^\\w\\s]+"," ",s).strip()
    
def _series(df,name,default=None):
    if name in df.columns: return df[name]
    return pd.Series([default]*len(df),index=df.index)

def validate_frame(df):
    out=pd.DataFrame(index=df.index)
    source=_series(df,"source_id","").fillna("").astype(str)
    date=pd.to_datetime(_series(df,"date"),errors="coerce")
    competition=_series(df,"competition").map(norm)
    level=_series(df,"competition_level").map(norm)
    continent=_series(df,"competition_continent").map(norm)
    wfd_id=_series(df,"competition_id").map(norm)
    comp=("SCH:"+level+":"+continent+":"+competition)
    comp=comp.where(source.eq("schochastics_football_data") & competition.ne(""),"")
    comp=comp.where(~source.eq("world_football_database"),"")
    comp=comp.mask(source.eq("world_football_database") & wfd_id.ne(""),"WFD:"+wfd_id)
    home=_series(df,"home_team","").fillna("").astype(str).str.strip()
    away=_series(df,"away_team","").fillna("").astype(str).str.strip()
    hg=pd.to_numeric(_series(df,"home_goals"),errors="coerce")
    ag=pd.to_numeric(_series(df,"away_goals"),errors="coerce")
    bad_score=hg.isna()|ag.isna()|(hg<0)|(ag<0)|(hg.mod(1)!=0)|(ag.mod(1)!=0)
    reasons=pd.Series("",index=df.index,dtype="object")
    checks=[
      (date.isna(),"INVALID_DATE"),(comp.eq(""),"MISSING_COMPETITION_ID"),
      (home.eq(""),"MISSING_HOME_TEAM"),(away.eq(""),"MISSING_AWAY_TEAM"),
      (bad_score,"INVALID_SCORE"),
    ]
    for mask,reason in checks:
        reasons.loc[mask]=reasons.loc[mask].map(lambda x:(x+";" if x else "")+reason)
    full_time=_series(df,"full_time","").map(norm)
    scope=full_time.map({"f":"REGULATION_90","e":"EXTRA_TIME","p":"PENALTY_SHOOTOUT"}).fillna("UNKNOWN")
    pen_home=pd.to_numeric(_series(df,"pen_home"),errors="coerce")
    pen_away=pd.to_numeric(_series(df,"pen_away"),errors="coerce")
    has_pen=pen_home.notna()|pen_away.notna()
    scope=scope.where(source.eq("schochastics_football_data"),"FINAL_SCORE_SCOPE_UNVERIFIED")
    scope=scope.mask(source.eq("world_football_database")&has_pen,"PENALTY_SHOOTOUT")
    home_id=_series(df,"home_team_id","").fillna("").astype(str).str.strip()
    away_id=_series(df,"away_team_id","").fillna("").astype(str).str.strip()
    row_id=_series(df,"source_row_id","").fillna("").astype(str)
    out["event_id"]=source+":"+row_id
    out["date"]=date.dt.strftime("%Y-%m-%d").fillna("")
    out["time_precision"]="DATE_ONLY"
    out["competition_id"]=comp
    for target,src in [
      ("competition_raw","competition"),("competition_level","competition_level"),
      ("competition_continent","competition_continent"),("country","country"),
      ("season","season"),("stage","round")]:
        out[target]=_series(df,src).where(_series(df,src).notna(),None)
    out["home_team"]=home; out["away_team"]=away
    out["home_team_id"]=(source+":"+home_id).where(home_id.ne(""),"")
    out["away_team_id"]=(source+":"+away_id).where(away_id.ne(""),"")
    out["home_goals"]=hg; out["away_goals"]=ag
    for target,src in [("half_home_goals","half_home_goals"),("half_away_goals","half_away_goals"),
                       ("pen_home","pen_home"),("pen_away","pen_away")]:
        out[target]=pd.to_numeric(_series(df,src),errors="coerce")
    out["result_scope"]=scope
    for target,src in [("source_id","source_id"),("source_license","source_license"),
                       ("source_url","source_url"),("source_row_id","source_row_id"),
                       ("upstream_source","upstream_source"),("upstream_source_url","upstream_source_url"),
                       ("upstream_license","upstream_licence")]:
        out[target]=_series(df,src)
    # Duplicate detection only within a source. Cross-source names are not assumed to
    # identify the same clubs; source-specific IDs and provenance remain intact.
    key=["source_id","competition_id","date","home_team","away_team","home_goals","away_goals"]
    dup=out.duplicated(key,keep="first")
    reasons.loc[dup]=reasons.loc[dup].map(lambda x:(x+";" if x else "")+"DUPLICATE_WITHIN_SOURCE")
    out["quality_status"]=reasons.eq("").map({True:"ACCEPTED",False:"QUARANTINE"})
    out["quality_reasons"]=reasons
    return out.reset_index(drop=True)

def main():
    if not IN.exists(): raise FileNotFoundError(f"Missing acquired dataset: {IN}")
    raw=pd.read_csv(IN,compression="gzip",low_memory=False)
    canonical=validate_frame(raw)
    good=canonical[canonical.quality_status=="ACCEPTED"].copy()
    bad=canonical[canonical.quality_status!="ACCEPTED"].copy()
    good.to_csv(OUT/"matches-global-canonical.csv.gz",index=False,compression="gzip")
    bad.to_csv(OUT/"matches-global-quarantine.csv.gz",index=False,compression="gzip")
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
