"""Idempotently append a validated CBA page capture to Git-tracked JSONL ledgers."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def append_unique(path: Path, records: list[dict], key_fields: tuple[str, ...]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing=set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            row=json.loads(line)
            existing.add(tuple(str(row.get(k, "")) for k in key_fields))
    added=0
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for row in records:
            key=tuple(str(row.get(k, "")) for k in key_fields)
            if key in existing: continue
            stream.write(canonical(row)+"\n")
            existing.add(key); added+=1
    return added

def import_capture(capture: dict, data_dir: Path) -> dict:
    if capture.get("sport") != "cba":
        raise ValueError("CBA ledger rejects non-CBA captures")
    required=("snapshot_id","event_id","event_time","captured_at","home_team","away_team")
    missing=[k for k in required if not capture.get(k)]
    if missing: raise ValueError("missing required fields: "+", ".join(missing))
    sid=capture["snapshot_id"]
    base={k:capture.get(k) for k in ("snapshot_id","sport","competition","event_id","event_time","captured_at","home_team","away_team","source_url","capture_type","missing_fields","direction_audit")}
    observations=[]
    for market in capture.get("markets", []):
        row=dict(market, sport="cba", competition=capture.get("competition"), event_id=capture["event_id"],
                 event_time=capture["event_time"], home_team=capture["home_team"], away_team=capture["away_team"],
                 snapshot_id=sid, captured_at=capture["captured_at"])
        if not row.get("source_company") or row.get("market") not in {"spread","total"}:
            raise ValueError("each market row requires source_company and a supported market")
        observations.append(row)
    histories=[]
    for result in capture.get("historical_results", []):
        row=dict(result, sport="cba", snapshot_id=sid, event_id=capture["event_id"], captured_at=capture["captured_at"])
        if not row.get("historical_event_id") or row.get("home_score") is None or row.get("away_score") is None:
            raise ValueError("historical result requires event id and both scores")
        histories.append(row)
    return {
        "snapshots_added": append_unique(data_dir/"market-history"/"snapshots.jsonl",[base],("snapshot_id",)),
        "observations_added": append_unique(data_dir/"market-history"/"observations.jsonl",observations,
            ("snapshot_id","source_company","market","period","timing")),
        "historical_results_added": append_unique(data_dir/"market-history"/"historical-results.jsonl",histories,
            ("snapshot_id","historical_event_id","source_company")),
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1]/"data")
    args=parser.parse_args()
    result=import_capture(json.loads(args.capture.read_text(encoding="utf-8")), args.data_dir)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))

if __name__=="__main__": main()
