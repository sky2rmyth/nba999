"""Append-only, idempotent prediction/recommendation/simulation/settlement event ledger (football)."""
from __future__ import annotations
import argparse,json
from pathlib import Path

SPORT="football"
def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def append_event(event:dict,data_dir:Path)->dict:
    if str(event.get("sport","")).lower()!=SPORT:
        raise ValueError(f"{SPORT} ledger rejects other sports")
    kind=event.get("event_type")
    if kind=="prediction":
        required=("prediction_id","snapshot_id","model_version","market","selection","decision","simulation")
        missing=[k for k in required if event.get(k) is None]
        if missing: raise ValueError("prediction missing: "+", ".join(missing))
        sim=event["simulation"]
        if not isinstance(sim,dict) or int(sim.get("runs",0))<=0 or sim.get("seed") is None:
            raise ValueError("simulation must include positive runs and a reproducible seed")
        if not isinstance(event.get("recommendations"),list):
            raise ValueError("recommendations must be a list, including explicit PASS decisions")
        key=event.get("event_id") or f"prediction:{event['prediction_id']}"
        path=data_dir/"prediction-ledger.jsonl"
    elif kind=="settlement":
        required=("prediction_id","status","home_score","away_score")
        missing=[k for k in required if event.get(k) is None]
        if missing: raise ValueError("settlement missing: "+", ".join(missing))
        if event["status"] not in {"win","loss","push","void"}:
            raise ValueError("invalid settlement status")
        key=event.get("event_id") or f"settlement:{event['prediction_id']}:{event['status']}:{event['home_score']}:{event['away_score']}"
        path=data_dir/"settlement-ledger.jsonl"
    else: raise ValueError("event_type must be prediction or settlement")
    path.parent.mkdir(parents=True,exist_ok=True)
    existing={}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item=json.loads(line); existing[item["ledger_event_id"]]=canonical(item)
    record=dict(event,ledger_event_id=str(key))
    encoded=canonical(record)
    if str(key) in existing:
        if existing[str(key)]!=encoded: raise ValueError("event_id collision: existing ledger event differs")
        return {"status":"duplicate_ignored","event_type":kind,"ledger_event_id":str(key),"added":0}
    with path.open("a",encoding="utf-8",newline="\n") as f: f.write(encoded+"\n")
    return {"status":"appended","event_type":kind,"ledger_event_id":str(key),"added":1}

def main():
    p=argparse.ArgumentParser(); p.add_argument("event",type=Path)
    p.add_argument("--data-dir",type=Path,default=Path(__file__).resolve().parents[1]/"data"/"history")
    a=p.parse_args()
    print(json.dumps(append_event(json.loads(a.event.read_text(encoding="utf-8")),a.data_dir),ensure_ascii=False))
if __name__=="__main__": main()
