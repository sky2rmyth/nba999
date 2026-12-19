#!/usr/bin/env python3
"""Import manually exported CBA player box-score CSVs with explicit provenance.

No encrypted endpoint access is performed. Missing upstream statistics remain
null; no zero-filling or derived possessions are fabricated.
"""
from __future__ import annotations
import argparse,csv,json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path


def _number(row,key,required=False):
    value=row.get(key)
    if value in (None,""):
        if required: raise ValueError(f"missing required CBA player field: {key}")
        return None
    number=float(value)
    if number<0: raise ValueError(f"negative CBA player stat: {key}")
    return number


def normalize(rows):
    seen=Counter();out=[]
    required=("game_id","event_time","team","player_id","source_url","source_license")
    for row in rows:
        for key in required:
            if row.get(key) in (None,""):
                raise ValueError(f"missing CBA player provenance field: {key}")
        dt=datetime.fromisoformat(str(row["event_time"]).replace("Z","+00:00"))
        if dt.tzinfo is None: raise ValueError("event_time must include timezone")
        item={"sport":"cba","event_id":str(row["game_id"]),"event_time":dt.isoformat(),
              "team":str(row["team"]),"player_id":str(row["player_id"]),
              "player_name":str(row.get("player_name","")),"source_url":str(row["source_url"]),
              "source_license":str(row["source_license"]),
              "rights_verified":str(row.get("rights_verified","")).strip().lower() in {"1","true","yes"}}
        for key in ("minutes_seconds","points","fgm","fg3m","fga","fta","orb","drb","tov",
                    "assists","steals","blocks","plus_minus"):
            item[key]=_number(row,key,required=(key in {"points","fgm","fg3m","fga","fta","orb","drb","tov"}))
        if item["fga"] and item["fga"]>0:
            item["efg_pct"]=(item["fgm"]+0.5*item["fg3m"])/item["fga"]
        else: item["efg_pct"]=None
        ts_denom=2*(item["fga"]+0.44*item["fta"])
        item["ts_pct"]=item["points"]/ts_denom if ts_denom>0 else None
        item["training_eligible"]=item["rights_verified"]
        key=(item["event_id"],item["player_id"])
        seen[key]+=1
        if seen[key]>1: raise ValueError("duplicate CBA event/player row")
        item["ingested_at_utc"]=datetime.now(timezone.utc).isoformat()
        out.append(item)
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True)
    ap.add_argument("--output",default="data/player_data/cba/player-boxscores.jsonl")
    args=ap.parse_args()
    with open(args.input,encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    data=normalize(rows);dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("w",encoding="utf-8") as f:
        for row in data:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")
    print(json.dumps({"player_rows":len(data),"games":len({x["event_id"] for x in data}),
                      "rights_verified_rows":sum(x["rights_verified"] for x in data),"output":str(dest)}))


if __name__=="__main__":main()
