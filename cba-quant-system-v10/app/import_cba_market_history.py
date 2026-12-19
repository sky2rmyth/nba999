#!/usr/bin/env python3
"""Import verified CBA historical market rows without inventing lines or rights.

One row per event/bookmaker/market/timing. The normalized spread line is the
home handicap: negative means home gives points. Unverified licensing is retained
for audit but marked ineligible for training unless explicitly cleared.
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ALIASES = {"ml":"moneyline","moneyline":"moneyline","spread":"spread","totals":"total","total":"total"}


def normalize(rows):
    seen = Counter()
    output = []
    for row in rows:
        for key in ("event_id","event_time","home_team","away_team","market","bookmaker",
                    "period","timing","source_url","source_license"):
            if row.get(key) in (None, ""):
                raise ValueError(f"missing CBA market provenance field: {key}")
        dt = datetime.fromisoformat(str(row["event_time"]).replace("Z","+00:00"))
        if dt.tzinfo is None:
            raise ValueError("event_time must include a timezone")
        market = ALIASES.get(str(row["market"]).strip().lower())
        if market is None:
            raise ValueError("unsupported CBA market")
        timing = str(row["timing"]).strip().lower()
        if timing not in {"opening","live","closing"}:
            raise ValueError("timing must be opening, live or closing")
        period = str(row["period"]).strip().lower()
        if period not in {"full_game","first_half","second_half","q1","q2","q3","q4"}:
            raise ValueError("unsupported CBA market period")
        def price(key):
            try: value = float(row[key])
            except (TypeError,ValueError): raise ValueError(f"missing/invalid {key}")
            if value <= 1.01: raise ValueError(f"{key} must be decimal odds > 1.01")
            return value
        item = {
            "sport":"cba","event_id":str(row["event_id"]),"event_time":dt.isoformat(),
            "home_team":str(row["home_team"]),"away_team":str(row["away_team"]),
            "market":market,"bookmaker":str(row["bookmaker"]),
            "period":period,"timing":timing,"source_url":str(row["source_url"]),
            "source_license":str(row["source_license"]),
            "rights_verified":str(row.get("rights_verified","")).strip().lower() in {"1","true","yes"},
        }
        if market == "moneyline":
            item.update({"line":0.0,"home_odds":price("home_odds"),"away_odds":price("away_odds")})
        elif market == "spread":
            if str(row.get("line_convention","")).strip().lower() != "home_handicap":
                raise ValueError("spread requires line_convention=home_handicap; no sign guessing")
            if row.get("line") in (None,""):
                raise ValueError("spread requires a real published line")
            item.update({"line":float(row["line"]),"home_odds":price("home_odds"),"away_odds":price("away_odds")})
        else:
            if row.get("line") in (None,""):
                raise ValueError("total requires a real published line")
            item.update({"line":float(row["line"]),"over_odds":price("over_odds"),"under_odds":price("under_odds")})
        if row.get("home_score") not in (None,"") and row.get("away_score") not in (None,""):
            item["home_score"] = float(row["home_score"])
            item["away_score"] = float(row["away_score"])
            item["settlement_available"] = True
        else:
            item["settlement_available"] = False
        item["training_eligible"] = bool(item["rights_verified"] and item["settlement_available"])
        key=(item["event_id"],item["bookmaker"],item["market"],item["period"],item["timing"])
        seen[key]+=1
        if seen[key]>1:
            raise ValueError("duplicate event/bookmaker/market/period/timing row")
        item["ingested_at_utc"]=datetime.now(timezone.utc).isoformat()
        output.append(item)
    return output


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True)
    ap.add_argument("--output",default="data/market-history/cba-verified-markets.jsonl")
    args=ap.parse_args()
    with open(args.input,encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    result=normalize(rows)
    dest=Path(args.output); dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("w",encoding="utf-8") as f:
        for row in result: f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")
    print(json.dumps({"rows":len(result),"training_eligible":sum(x["training_eligible"] for x in result),
                      "events":len({x["event_id"] for x in result}),"output":str(dest)},ensure_ascii=False))


if __name__=="__main__": main()
