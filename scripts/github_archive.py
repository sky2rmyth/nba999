#!/usr/bin/env python3
"""GitHub-native append-only archive for NBA, CBA and football."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "archive"
SPORTS = {"NBA": "NBA", "CBA": "CBA", "FOOTBALL": "FB"}
KINDS = {"match", "odds", "analysis", "simulation", "recommendation", "prediction", "result", "training"}
FILES = {
    "odds": "odds_snapshots.jsonl",
    "analysis": "analyses.jsonl",
    "simulation": "simulations.jsonl",
    "recommendation": "recommendations.jsonl",
    "prediction": "predictions.jsonl",
    "result": "results.jsonl",
    "training": "training.jsonl",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def allocate_code(sport: str) -> str:
    counters_path = ARCHIVE / "counters.json"
    counters = read_json(counters_path) if counters_path.exists() else {s: 0 for s in SPORTS}
    counters.setdefault(sport, 0)
    counters[sport] += 1
    write_json(counters_path, counters)
    return f"{SPORTS[sport]}-{counters[sport]:08d}"


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("archive")
    p.add_argument("--sport", choices=sorted(SPORTS), required=True)
    p.add_argument("--kind", choices=sorted(KINDS), required=True)
    p.add_argument("--payload", required=True, help="JSON object; use @file or - for stdin")
    p.add_argument("--match-code", default="", help="Required for non-match records")
    args = parser.parse_args()

    raw = sys.stdin.read() if args.payload == "-" else (
        read_json(Path(args.payload[1:])) if args.payload.startswith("@") else json.loads(args.payload)
    )
    if not isinstance(raw, dict):
        raise SystemExit("Payload must be a JSON object")

    sport = args.sport
    row = dict(raw)
    row["sport"] = sport
    row.setdefault("recorded_at", now())

    if args.kind == "match":
        row.setdefault("match_code", allocate_code(sport))
        row.setdefault("captured_at", now())
        if not row.get("home_team") or not row.get("away_team"):
            raise SystemExit("Match record requires home_team and away_team")
        append_jsonl(ARCHIVE / sport.lower() / "matches.jsonl", row)
        print(row["match_code"])
        return 0

    match_code = args.match_code or row.get("match_code")
    if not match_code:
        raise SystemExit("Non-match records require --match-code or payload.match_code")
    if not match_code.startswith(SPORTS[sport] + "-"):
        raise SystemExit(f"Match code {match_code} does not belong to {sport}")
    row["match_code"] = match_code
    append_jsonl(ARCHIVE / sport.lower() / FILES[args.kind], row)
    print(match_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
