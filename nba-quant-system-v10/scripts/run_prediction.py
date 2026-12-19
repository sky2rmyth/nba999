"""Execute one validated NBA V11 page capture through the isolated model pipeline."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from app.pipeline import run_nba_prediction_from_history
from app.train_history import fetch_games, load_cached_games
from app.page_snapshot import validate_page_snapshot

ROOT = Path(__file__).resolve().parents[1]

NBA_TEAM_ALIASES = {
    "亚特兰大老鹰": "Atlanta Hawks", "波士顿凯尔特人": "Boston Celtics",
    "布鲁克林篮网": "Brooklyn Nets", "夏洛特黄蜂": "Charlotte Hornets",
    "芝加哥公牛": "Chicago Bulls", "克利夫兰骑士": "Cleveland Cavaliers",
    "达拉斯独行侠": "Dallas Mavericks", "丹佛掘金": "Denver Nuggets",
    "底特律活塞": "Detroit Pistons", "金州勇士": "Golden State Warriors",
    "休斯顿火箭": "Houston Rockets", "印第安纳步行者": "Indiana Pacers",
    "洛杉矶快船": "LA Clippers", "洛杉矶湖人": "Los Angeles Lakers",
    "孟菲斯灰熊": "Memphis Grizzlies", "迈阿密热火": "Miami Heat",
    "密尔沃基雄鹿": "Milwaukee Bucks", "明尼苏达森林狼": "Minnesota Timberwolves",
    "新奥尔良鹈鹕": "New Orleans Pelicans", "纽约尼克斯": "New York Knicks",
    "俄克拉荷马雷霆": "Oklahoma City Thunder", "奥兰多魔术": "Orlando Magic",
    "费城76人": "Philadelphia 76ers", "菲尼克斯太阳": "Phoenix Suns",
    "波特兰开拓者": "Portland Trail Blazers", "萨克拉门托国王": "Sacramento Kings",
    "圣安东尼奥马刺": "San Antonio Spurs", "多伦多猛龙": "Toronto Raptors",
    "犹他爵士": "Utah Jazz", "华盛顿奇才": "Washington Wizards",
}


def normalize_titan007_structured_capture(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert browser-extractor NBA JSON into the normalized V11 snapshot contract."""
    if payload.get("markets") and payload.get("snapshot_id"):
        return payload
    if str(payload.get("sport", "")).lower() != "nba" or not payload.get("companies"):
        raise ValueError("NBA capture must be normalized or use the Titan007 structured capture schema")
    event_id = str(payload.get("event_id") or "")
    home = NBA_TEAM_ALIASES.get(str(payload.get("home_team") or ""), payload.get("home_team"))
    away = NBA_TEAM_ALIASES.get(str(payload.get("away_team") or ""), payload.get("away_team"))
    tipoff = str(payload.get("tipoff") or "")
    if not event_id or not home or not away or not tipoff:
        raise ValueError("structured NBA capture requires event_id, teams and tipoff")
    event_text = re.sub(r"\s+(\+\d{2}:\d{2})$", r"\1", tipoff)
    event_time = datetime.fromisoformat(event_text.replace(" ", "T", 1)).isoformat()
    captured_at = str(payload.get("captured_at") or datetime.now().astimezone().isoformat())
    snapshot_id = str(payload.get("snapshot_id") or
                      "titan007-nba-" + event_id + "-" + re.sub(r"[^0-9]", "", captured_at))
    markets = []
    for row in payload.get("companies", []):
        if not isinstance(row, (list, tuple)) or len(row) < 13:
            continue
        company = str(row[0] or "unknown")
        try:
            opening_spread, opening_total, live_spread, live_total = map(float, row[1:5])
            values = list(map(float, row[5:13]))
        except (TypeError, ValueError):
            continue
        for timing, spread, total, home_price, away_price, over_price, under_price in (
            ("opening", opening_spread, opening_total, values[0], values[1], values[4], values[5]),
            ("live", live_spread, live_total, values[2], values[3], values[6], values[7]),
        ):
            common = {
                "source_company": company, "source_label": f"Titan007:{company}:HK_ODDS",
                "timing": timing, "period": "full_game", "direction_verified": False,
                "source_row": list(row),
            }
            markets.append({
                **common, "market": "spread", "line": -spread, "raw_line": spread,
                "home_odds": home_price + 1.0, "away_odds": away_price + 1.0,
            })
            markets.append({
                **common, "market": "total", "line": total, "raw_line": total,
                "over_odds": over_price + 1.0, "under_odds": under_price + 1.0,
            })
    if not markets:
        raise ValueError("structured NBA capture contains no usable bookmaker rows")
    missing = list(payload.get("missing_fields", []))
    if "spread_direction_not_corroborated" not in missing:
        missing.append("spread_direction_not_corroborated")
    return {
        "snapshot_id": snapshot_id, "sport": "nba", "competition": "NBA",
        "event_id": event_id, "event_time": event_time, "captured_at": captured_at,
        "home_team": str(home), "away_team": str(away), "markets": markets,
        "source_url": payload.get("source_url"),
        "source_page_title": payload.get("page_title") or payload.get("page_title"),
        "raw_excerpt": json.dumps(payload, ensure_ascii=False),
        "missing_fields": missing,
        "direction_audit": {"structured_capture_rows": len(payload.get("companies", [])),
                            "spread_direction_verified": 0},
    }



def _existing_snapshot_predictions(database_path: str, snapshot_id: str) -> list[str]:
    """Prevent repeated page-capture runs from creating duplicate predictions."""
    path = Path(database_path)
    if not path.exists():
        return []
    with sqlite3.connect(path) as db:
        table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='predictions'"
        ).fetchone()
        if not table:
            return []
        rows = db.execute(
            "SELECT prediction_id FROM predictions WHERE snapshot_id=? ORDER BY predicted_at",
            (snapshot_id,),
        ).fetchall()
    return [str(row[0]) for row in rows]


def run_capture_payload(
    payload: dict[str, Any], historical_games: list[dict[str, Any]], *,
    database_path: str, n_simulations: int = 200_000,
    raw_page_content: str | None = None, code_commit: str | None = None,
) -> dict[str, Any]:
    payload = normalize_titan007_structured_capture(payload)
    snapshot = validate_page_snapshot(payload)
    if snapshot.sport != "nba":
        raise ValueError("NBA runner rejects non-NBA page captures")
    existing = _existing_snapshot_predictions(database_path, snapshot.snapshot_id)
    if existing:
        return {"sport": "nba", "snapshot_id": snapshot.snapshot_id,
                "status": "ALREADY_ARCHIVED", "existing_prediction_ids": existing}
    return run_nba_prediction_from_history(
        payload, historical_games, database_path=database_path,
        n_simulations=n_simulations, raw_page_content=raw_page_content,
        code_commit=code_commit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, help="JSON file under data/page-captures")
    parser.add_argument("--first-season", type=int, default=2024)
    parser.add_argument("--last-season", type=int, default=2026)
    parser.add_argument("--request-delay", type=float, default=0.25)
    parser.add_argument("--simulations", type=int, default=200_000)
    parser.add_argument("--database", default=str(ROOT / "data" / "prediction-archive.sqlite3"))
    args = parser.parse_args()

    capture_path = (ROOT / args.capture).resolve()
    capture_root = (ROOT / "data" / "page-captures").resolve()
    if not capture_path.is_relative_to(capture_root) or not capture_path.is_file():
        raise ValueError("--capture must name an existing JSON file inside data/page-captures")
    payload = json.loads(capture_path.read_text(encoding="utf-8"))
    payload = normalize_titan007_structured_capture(payload)
    snapshot = validate_page_snapshot(payload)
    if snapshot.sport != "nba":
        raise ValueError("capture sport must be nba")

    cache_path = ROOT / "data" / "training" / "games.jsonl"
    games = (load_cached_games(cache_path, "nba") if cache_path.exists()
             else fetch_games("nba", args.first_season, args.last_season, args.request_delay))
    result = run_capture_payload(
        payload, games, database_path=args.database,
        n_simulations=args.simulations,
        raw_page_content=payload.get("raw_excerpt"),
        code_commit=os.getenv("CODE_COMMIT"),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
