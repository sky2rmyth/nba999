"""Idempotent append-only import of football structured page captures."""
from __future__ import annotations
import argparse,json
from pathlib import Path

def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def append_unique(path,rows,key_fields):
    path.parent.mkdir(parents=True,exist_ok=True); seen=set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r=json.loads(line); seen.add(tuple(str(r.get(k,"")) for k in key_fields))
    added=0
    with path.open("a",encoding="utf-8",newline="\n") as f:
        for r in rows:
            key=tuple(str(r.get(k,"")) for k in key_fields)
            if key not in seen: f.write(canonical(r)+"\n"); seen.add(key); added+=1
    return added

def import_capture(capture,data_dir:Path):
    if capture.get("sport")!="football": raise ValueError("football ledger rejects non-football captures")
    required=("snapshot_id","event_id","event_time","captured_at","home_team","away_team")
    missing=[k for k in required if not capture.get(k)]
    if missing: raise ValueError("missing fields: "+", ".join(missing))
    sid=capture["snapshot_id"]
    snap={k:capture.get(k) for k in ("snapshot_id","sport","competition","event_id","event_time","captured_at","home_team","away_team","source_url","source_page_title","capture_type","missing_fields")}
    obs=[]
    for m in capture.get("markets",[]):
        if m.get("market") not in {"1x2","asian_handicap","total","btts"} or not m.get("source_company"):
            raise ValueError("market observation missing supported market/company")
        if m["market"] in {"asian_handicap","total"} and m.get("line") is None: raise ValueError("market line missing")
        obs.append(dict(m,snapshot_id=sid,sport="football",event_id=capture["event_id"],captured_at=capture["captured_at"],home_team=capture["home_team"],away_team=capture["away_team"],competition=capture.get("competition")))
    history=[]
    for h in capture.get("historical_results",[]):
        if not h.get("historical_event_id") or h.get("home_goals") is None or h.get("away_goals") is None: raise ValueError("historical result missing id or score")
        history.append(dict(h,snapshot_id=sid,sport="football",event_id=capture["event_id"],captured_at=capture["captured_at"]))
    return {"snapshots_added":append_unique(data_dir/"market-history"/"snapshots.jsonl",[snap],("snapshot_id",)),
      "observations_added":append_unique(data_dir/"market-history"/"observations.jsonl",obs,("snapshot_id","source_company","market","period","timing")),
      "historical_results_added":append_unique(data_dir/"market-history"/"historical-results.jsonl",history,("snapshot_id","historical_event_id","source_company"))}

def main():
    p=argparse.ArgumentParser();p.add_argument("capture",type=Path);p.add_argument("--data-dir",type=Path,default=Path(__file__).resolve().parents[1]/"data");a=p.parse_args()
    print(json.dumps(import_capture(json.loads(a.capture.read_text(encoding="utf-8")),a.data_dir),ensure_ascii=False,sort_keys=True))
if __name__=="__main__":main()
