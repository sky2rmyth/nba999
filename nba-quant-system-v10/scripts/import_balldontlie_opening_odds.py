"""Import BALLDONTLIE historical NBA opening odds and join them to final scores.

Requires a GOAT-tier BALLDONTLIE key. Never fabricates odds: missing markets are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://api.balldontlie.io/nba/v2/odds/opening"
SUPPORTED_SEASONS_FROM = 2025


def american_to_decimal(value: Any) -> float | None:
    if value is None or value == "":
        return None
    price = float(value)
    if price == 0:
        raise ValueError("American odds cannot be zero")
    return 1.0 + (price / 100.0 if price > 0 else 100.0 / abs(price))


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _settle_spread(home_score: float, away_score: float, line: float) -> str:
    margin = home_score + line - away_score
    return "win" if margin > 0 else "loss" if margin < 0 else "push"


def _settle_total(home_score: float, away_score: float, line: float) -> str:
    total = home_score + away_score
    return "over" if total > line else "under" if total < line else "push"


def _append_unique(path: Path, rows: list[dict], keys: tuple[str, ...]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                seen.add(tuple(str(row.get(k, "")) for k in keys))
    added = 0
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            key = tuple(str(row.get(k, "")) for k in keys)
            if key not in seen:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
                seen.add(key)
                added += 1
    return added


def load_completed_games(path: Path) -> dict[str, dict]:
    games = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("game_id") is None or row.get("home_score") is None or row.get("away_score") is None:
                continue
            if int(row.get("season") or 0) < SUPPORTED_SEASONS_FROM:
                continue
            games[str(row["game_id"])] = row
    return games


def fetch_opening_odds(game_ids: list[str], *, api_key: str, session=None,
                       request_delay: float = 0.0) -> list[dict]:
    client = session or requests.Session()
    client.headers.update({"Authorization": api_key})
    records = []
    for offset in range(0, len(game_ids), 50):
        chunk = game_ids[offset:offset + 50]
        cursor = None
        seen_cursors = set()
        while True:
            params = [("per_page", 100)] + [("game_ids[]", game_id) for game_id in chunk]
            if cursor is not None:
                params.append(("cursor", cursor))
            response = None
            for attempt in range(6):
                candidate = client.get(API_URL, params=params, timeout=45)
                if candidate.status_code == 429:
                    time.sleep(max(request_delay, min(60.0, 2.0 ** (attempt + 2))))
                    continue
                response = candidate
                break
            if response is None:
                raise RuntimeError("BALLDONTLIE opening-odds endpoint remained rate-limited after 6 retries")
            if response.status_code in (401, 403):
                raise RuntimeError("BALLDONTLIE opening odds require GOAT-tier access; verify NBA API key entitlement")
            response.raise_for_status()
            payload = response.json()
            records.extend(payload.get("data", []))
            next_cursor = (payload.get("meta") or {}).get("next_cursor")
            if not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
            if request_delay:
                time.sleep(request_delay)
    return records


def normalize_odds_record(odds: dict, games_by_id: dict[str, dict]) -> tuple[dict | None, list[dict]]:
    game_id = str(odds.get("game_id", ""))
    game = games_by_id.get(game_id)
    if game is None:
        return None, []
    vendor = str(odds.get("vendor") or "").strip()
    if not vendor:
        return None, []
    opened_at = odds.get("opened_at") or odds.get("updated_at")
    if not opened_at:
        return None, []
    snapshot_id = f"balldontlie-opening-{game_id}-{vendor}"
    base = {
        "snapshot_id": snapshot_id, "sport": "nba", "competition": "NBA",
        "event_id": game_id, "event_time": game["date"],
        "captured_at": opened_at, "home_team": game["home_team"],
        "away_team": game["away_team"], "source_company": vendor,
        "source_label": "BALLDONTLIE:opening_odds",
    }
    observations, historical = [], {
        "historical_event_id": game_id, "competition": "NBA",
        "match_date": str(game["date"])[:10], "home_team": game["home_team"],
        "away_team": game["away_team"], "home_score": float(game["home_score"]),
        "away_score": float(game["away_score"]), "source_company": vendor,
        "snapshot_id": snapshot_id, "event_id": game_id, "sport": "nba",
        "captured_at": opened_at, "odds_source": "BALLDONTLIE",
    }

    spread = _number(odds.get("spread_home_value"))
    home_spread_odds = american_to_decimal(odds.get("spread_home_odds"))
    away_spread_odds = american_to_decimal(odds.get("spread_away_odds"))
    if spread is not None and home_spread_odds and away_spread_odds:
        observations.append(dict(base, market="spread", period="full_game", timing="opening",
            line=spread, raw_line=odds.get("spread_home_value"),
            home_odds=home_spread_odds, away_odds=away_spread_odds,
            direction_verified=True, opened_at=opened_at))
        historical.update(normalized_home_spread=spread, spread_home_odds=home_spread_odds,
            spread_away_odds=away_spread_odds,
            home_cover_result=_settle_spread(float(game["home_score"]), float(game["away_score"]), spread))

    total_line = _number(odds.get("total_value"))
    over_odds = american_to_decimal(odds.get("total_over_odds"))
    under_odds = american_to_decimal(odds.get("total_under_odds"))
    if total_line is not None and over_odds and under_odds:
        observations.append(dict(base, market="total", period="full_game", timing="opening",
            line=total_line, raw_line=odds.get("total_value"),
            over_odds=over_odds, under_odds=under_odds, opened_at=opened_at))
        historical.update(total_line=total_line, total_over_odds=over_odds,
            total_under_odds=under_odds,
            total_result=_settle_total(float(game["home_score"]), float(game["away_score"]), total_line))

    home_ml = american_to_decimal(odds.get("moneyline_home_odds"))
    away_ml = american_to_decimal(odds.get("moneyline_away_odds"))
    if home_ml and away_ml:
        observations.append(dict(base, market="moneyline", period="full_game", timing="opening",
            line=None, home_odds=home_ml, away_odds=away_ml, opened_at=opened_at))
        hs, aws = float(game["home_score"]), float(game["away_score"])
        historical.update(moneyline_home_odds=home_ml, moneyline_away_odds=away_ml,
            moneyline_result="HOME" if hs > aws else "AWAY" if aws > hs else "DRAW")

    if not observations:
        return None, []
    snapshot = {k: base[k] for k in ("snapshot_id", "sport", "competition", "event_id",
        "event_time", "captured_at", "home_team", "away_team", "source_label")}
    snapshot["source_url"] = "https://docs.balldontlie.io/#get-opening-betting-odds"
    return snapshot, observations + [dict(historical, _record_type="historical_result")]


def import_opening_odds(*, games_path: Path, data_dir: Path, api_key: str,
                        session=None, request_delay: float = 0.0) -> dict:
    games = load_completed_games(games_path)
    if not games:
        raise RuntimeError("No completed NBA games from supported odds seasons (2025+) in games.jsonl")
    odds = fetch_opening_odds(sorted(games), api_key=api_key, session=session,
                              request_delay=request_delay)
    snapshots, observations, results = [], [], []
    for item in odds:
        snapshot, rows = normalize_odds_record(item, games)
        if snapshot is None:
            continue
        snapshots.append(snapshot)
        observations.extend(x for x in rows if x.get("_record_type") != "historical_result")
        results.extend({k: v for k, v in x.items() if k != "_record_type"}
                       for x in rows if x.get("_record_type") == "historical_result")

    snap_count = _append_unique(data_dir / "market-history" / "snapshots.jsonl",
        snapshots, ("snapshot_id",))
    obs_count = _append_unique(data_dir / "market-history" / "observations.jsonl",
        observations, ("snapshot_id", "source_company", "market", "period", "timing"))
    result_count = _append_unique(data_dir / "market-history" / "historical-results.jsonl",
        results, ("historical_event_id", "source_company"))
    return {
        "status": "IMPORTED", "sport": "nba", "completed_games_checked": len(games),
        "opening_odds_records_returned": len(odds), "snapshots_added": snap_count,
        "observations_added": obs_count, "historical_results_added": result_count,
        "unique_games_with_opening_odds": len({x["event_id"] for x in snapshots}),
        "bookmakers": sorted({x["source_company"] for x in observations}),
        "markets": {m: sum(x["market"] == m for x in observations)
                    for m in sorted({x["market"] for x in observations})},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=Path, default=ROOT / "data" / "training" / "games.jsonl")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--request-delay", type=float, default=0.0)
    args = parser.parse_args()
    key = os.getenv("BALLDONTLIE_API_KEY")
    if not key:
        raise RuntimeError("Missing BALLDONTLIE_API_KEY")
    print(json.dumps(import_opening_odds(games_path=args.games, data_dir=args.data_dir,
        api_key=key, request_delay=args.request_delay), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
