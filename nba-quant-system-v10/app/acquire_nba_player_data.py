#!/usr/bin/env python3
"""Fetch free NBA player/box-score/rotation data via the nba_api client.

NBA.com data terms apply. This writes local raw JSON only; it does not publish or
redistribute NBA data. Respect endpoint throttling and retain source timestamps.
"""
from __future__ import annotations
import argparse, json, time
from datetime import datetime, timezone
from pathlib import Path


ENDPOINTS = (
    "BoxScoreTraditionalV3",
    "BoxScoreAdvancedV3",
    "BoxScoreFourFactorsV3",
    "BoxScoreSummaryV3",
    "GameRotation",
)


def fetch_game(game_id: str, output: Path, delay_seconds: float = 1.2) -> Path:
    if not (len(game_id) == 10 and game_id.isdigit()):
        raise ValueError("NBA game_id must be a 10-digit string")
    try:
        from nba_api.stats import endpoints
    except ImportError as exc:
        raise RuntimeError("Install requirements-player-data.txt to fetch NBA data") from exc
    payload = {
        "sport": "nba", "game_id": game_id,
        "source": "NBA.com stats via nba_api (community client)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "license_note": "NBA.com Terms of Use apply; local research cache only.",
        "datasets": {},
        "endpoint_errors": {},
    }
    for name in ENDPOINTS:
        endpoint_cls = getattr(endpoints, name, None)
        if endpoint_cls is None:
            payload["endpoint_errors"][name] = "endpoint class unavailable in installed nba_api version"
            continue
        last_error = None
        for attempt in range(3):
            try:
                obj = endpoint_cls(game_id=game_id, timeout=60)
                payload["datasets"][name] = obj.get_dict()
                last_error = None
                break
            except Exception as exc:  # upstream endpoints are intermittently unavailable
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
        if last_error:
            payload["endpoint_errors"][name] = last_error
        time.sleep(max(1.0, delay_seconds))
    if not payload["datasets"]:
        raise RuntimeError(f"all NBA endpoints failed for {game_id}: {payload['endpoint_errors']}")
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"{game_id}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-id", action="append", required=True, help="10-digit NBA game ID; repeat for multiple games")
    ap.add_argument("--output", default="data/player_data/nba")
    ap.add_argument("--delay", type=float, default=1.2)
    args = ap.parse_args()
    for game_id in args.game_id:
        path = fetch_game(game_id, Path(args.output), args.delay)
        print(path)


if __name__ == "__main__":
    main()
