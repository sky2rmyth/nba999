"""Idempotently append NBA page captures to NBA-only Git-tracked JSONL ledgers."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def _canonical(row):
    return json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def _append_unique(path: Path, rows: list[dict], fields: tuple[str,...]) -> int:
    path.parent.mkdir(parents=True,exist_ok=True)
    seen=set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item=json.loads(line); seen.add(tuple(str(item.get(k,"")) for k in fields))
    added=0
    with path.open("a",encoding="utf-8",newline="\n") as stream:
        for item in rows:
            key=tuple(str(item.get(k,"")) for k in fields)
            if key not in seen:
                stream.write(_canonical(item)+"\n"); seen.add(key); added+=1
    return added

def import_capture(capture: dict,data_dir: Path) -> dict:
    if str(capture.get("sport","")).lower()!="nba":
        raise ValueError("NBA ledger rejects non-NBA captures")
    required=("snapshot_id","event_id","event_time","captured_at","home_team","away_team")
    missing=[k for k in required if not capture.get(k)]
    if missing: raise ValueError("missing required fields: "+", ".join(missing))
    sid=capture["snapshot_id"]
    snapshot={k:capture.get(k) for k in ("snapshot_id","sport","competition","event_id","event_time","captured_at","home_team","away_team","source_url","source_page_title","missing_fields","direction_audit")}
    observations=[]
    for market in capture.get("markets",[]):
        if not market.get("source_company") or market.get("market") not in {"spread","total","moneyline"}:
            raise ValueError("each NBA market row requires source_company and supported market")
        observations.append(dict(market,sport="nba",snapshot_id=sid,event_id=capture["event_id"],
            event_time=capture["event_time"],captured_at=capture["captured_at"],
            home_team=capture["home_team"],away_team=capture["away_team"],competition=capture.get("competition")))
    history=[]
    for result in capture.get("historical_results",[]):
        if not result.get("historical_event_id") or result.get("home_score") is None or result.get("away_score") is None:
            raise ValueError("NBA historical result requires event id and both scores")
        history.append(dict(result,sport="nba",snapshot_id=sid,event_id=capture["event_id"],captured_at=capture["captured_at"]))
    return {
        "snapshots_added":_append_unique(data_dir/"market-history"/"snapshots.jsonl",[snapshot],("snapshot_id",)),
        "observations_added":_append_unique(data_dir/"market-history"/"observations.jsonl",observations,
            ("snapshot_id","source_company","market","period","timing")),
        "historical_results_added":_append_unique(data_dir/"market-history"/"historical-results.jsonl",history,
            ("snapshot_id","historical_event_id","source_company")),
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("capture",type=Path)
    parser.add_argument("--data-dir",type=Path,default=Path(__file__).resolve().parents[1]/"data")
    args=parser.parse_args()
    print(json.dumps(import_capture(json.loads(args.capture.read_text(encoding="utf-8")),args.data_dir),ensure_ascii=False,sort_keys=True))
if __name__=="__main__": main()
