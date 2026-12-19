#!/usr/bin/env python3
"""Import manually exported CBA official box-score CSVs into normalized JSONL.

The current public CBA endpoints are unofficially documented and their terms
have not been established. This importer deliberately does not call/decrypt them.
"""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ("fgm", "fg3m", "fga", "fta", "tov", "orb", "drb")


def normalize(rows):
    grouped = defaultdict(list)
    for row in rows:
        for key in ("game_id", "event_time", "team", "opponent", *FIELDS):
            if row.get(key) in (None, ""):
                raise ValueError(f"missing CBA CSV field: {key}")
        grouped[str(row["game_id"])].append(row)
    output = []
    for game_id, pair in grouped.items():
        if len(pair) != 2:
            raise ValueError(f"CBA game {game_id} must contain exactly two team rows")
        if pair[0]["team"] == pair[1]["team"] or pair[0]["opponent"] != pair[1]["team"] or pair[1]["opponent"] != pair[0]["team"]:
            raise ValueError(f"CBA game {game_id} team/opponent mapping is inconsistent")
        for row in pair:
            values = {k: float(row[k]) for k in FIELDS}
            if values["fga"] <= 0 or min(values.values()) < 0 or values["fg3m"] > values["fgm"]:
                raise ValueError(f"invalid CBA box-score counts for {game_id}/{row['team']}")
        for row, opp in ((pair[0], pair[1]), (pair[1], pair[0])):
            x = {k: float(row[k]) for k in FIELDS}
            opp_drb = float(opp["drb"])
            denom = x["fga"] + 0.44 * x["fta"] + x["tov"]
            if denom <= 0:
                raise ValueError("invalid CBA four-factor denominator")
            output.append({
                "sport": "cba", "event_id": game_id,
                "event_time": row["event_time"], "team": row["team"],
                "opponent": row["opponent"], **x, "opp_drb": opp_drb,
                "efg_pct": (x["fgm"] + 0.5 * x["fg3m"]) / x["fga"],
                "tov_pct": x["tov"] / denom,
                "orb_pct": x["orb"] / (x["orb"] + opp_drb) if x["orb"] + opp_drb else 0.0,
                "ft_rate": x["fta"] / x["fga"],
                "possessions_estimate": x["fga"] + 0.44 * x["fta"] + x["tov"] - x["orb"],
                "source": row.get("source", "manual-official-boxscore-export"),
                "source_url": row.get("source_url", ""),
                "source_license": row.get("source_license", "not_verified"),
                "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
            })
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with two team rows per finished CBA game")
    ap.add_argument("--output", default="data/player_data/cba/team-boxscores.jsonl")
    args = ap.parse_args()
    with open(args.input, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    normalized = normalize(rows)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for row in normalized:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(normalized), "games": len(normalized)//2, "output": str(dest)}))


if __name__ == "__main__":
    main()
