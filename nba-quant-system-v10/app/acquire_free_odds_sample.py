#!/usr/bin/env python3
"""Acquire the CC BY 4.0 Odds-API.io public historical closing-odds sample."""
from __future__ import annotations
import argparse, csv, hashlib, json, urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://huggingface.co/datasets/odds-api-io/historical-closing-odds-sample/resolve/main/"
FILES = ("closing_odds.csv", "events.csv", "LICENSE.txt", "SHA256SUMS")
EXPECTED = {"football": "Football", "nba": "Basketball"}
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "historical_odds"

def download(name: str, dest: Path) -> None:
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "sports-model-free-data-import/1.0"})
    with urllib.request.urlopen(req, timeout=90) as response, dest.open("wb") as f:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk: break
            f.write(chunk)

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path: Path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", choices=EXPECTED, required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "source"
    raw.mkdir(exist_ok=True)
    for name in FILES: download(name, raw / name)

    sums = {}
    for line in (raw / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2: sums[parts[1].lstrip("*")] = parts[0]
    for name in FILES:
        actual = sha256(raw / name)
        expected = sums.get(name)
        if expected and actual.lower() != expected.lower():
            raise RuntimeError(f"SHA256 mismatch for {name}: {actual} != {expected}")

    all_odds = read_csv(raw / "closing_odds.csv")
    all_events = read_csv(raw / "events.csv")
    sport = EXPECTED[args.sport]
    odds = [r for r in all_odds if r.get("sport") == sport]
    event_ids = {r.get("event_id") for r in odds}
    events = [r for r in all_events if r.get("sport") == sport and r.get("event_id") in event_ids]
    if not odds or not events: raise RuntimeError(f"No rows found for sport={sport}")

    keys = Counter((r["event_id"], r["bookmaker"], r["market"]) for r in odds)
    duplicate_keys = sum(n - 1 for n in keys.values() if n > 1)
    bad_prices, missing_lines = 0, 0
    market_rows, bookmaker_rows = Counter(), Counter()
    league_events = defaultdict(set)
    for r in odds:
        market = r.get("market", "")
        market_rows[market] += 1
        bookmaker_rows[r.get("bookmaker", "")] += 1
        league_events[r.get("league", "")].add(r["event_id"])
        price_fields = {"ML": ("price_home", "price_away"), "Spread": ("price_home", "price_away"),
                        "Totals": ("price_over", "price_under")}.get(market, ())
        for field in price_fields:
            try:
                if float(r.get(field, "")) <= 1.01: bad_prices += 1
            except (TypeError, ValueError): bad_prices += 1
        if market in ("Spread", "Totals"):
            try: float(r.get("line", ""))
            except (TypeError, ValueError): missing_lines += 1

    if duplicate_keys: raise RuntimeError(f"Duplicate event/bookmaker/market keys: {duplicate_keys}")
    if bad_prices: raise RuntimeError(f"Invalid/missing decimal prices: {bad_prices}")
    if missing_lines: raise RuntimeError(f"Missing spread/total lines: {missing_lines}")

    write_csv(OUT / f"{args.sport}-closing-odds.csv", odds, list(odds[0].keys()))
    write_csv(OUT / f"{args.sport}-events.csv", events, list(events[0].keys()))
    manifest = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "odds-api-io/historical-closing-odds-sample", "dataset_version": "1.1.0",
        "license": "CC BY 4.0",
        "attribution": "Closing odds data from Odds-API.io, licensed under CC BY 4.0.",
        "dataset_card": "https://huggingface.co/datasets/odds-api-io/historical-closing-odds-sample",
        "sport": sport, "odds_rows": len(odds), "events": len(events),
        "leagues": {k: len(v) for k, v in sorted(league_events.items())},
        "markets": dict(sorted(market_rows.items())),
        "bookmaker_rows": dict(sorted(bookmaker_rows.items())),
        "unique_event_bookmaker_market_keys": len(keys), "duplicate_keys": duplicate_keys,
        "invalid_or_missing_prices": bad_prices, "missing_spread_or_total_lines": missing_lines,
        "date_min": min(r["kickoff_utc"] for r in events), "date_max": max(r["kickoff_utc"] for r in events),
        "source_sha256": {name: sha256(raw / name) for name in FILES},
        "settlement_notes": {
            "football": "Premier League 1X2 is 90 minutes plus stoppage time; Spread rows are Asian handicap.",
            "nba": "ML, Spread and Totals settlement include overtime; final scores include overtime."},
        "limitations": ["Partial 2025-26 sample, not a full archive.", "Closing odds only; no opening odds or intraday movement.",
                        "No CBA rows in this dataset.", "No missing markets or lines are inferred."]
    }
    (OUT / f"{args.sport}-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
