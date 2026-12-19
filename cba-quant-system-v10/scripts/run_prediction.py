"""Execute one validated CBA V10 page capture with the trained CBA-only model."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from app.pipeline import run_cba_prediction_from_trained_model
from app.train_history import fetch_games, load_cached_games
from app.page_snapshot import validate_page_snapshot

ROOT = Path(__file__).resolve().parents[1]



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
    database_path: str, model_dir: str | None = None,
    n_simulations: int = 200_000,
    raw_page_content: str | None = None, code_commit: str | None = None,
) -> dict[str, Any]:
    if str(payload.get("sport", "")).lower() != "cba":
        raise ValueError("CBA runner rejects non-CBA page captures")
    snapshot = validate_page_snapshot(payload)
    existing = _existing_snapshot_predictions(database_path, snapshot.snapshot_id)
    if existing:
        return {"sport": "cba", "snapshot_id": snapshot.snapshot_id,
                "status": "ALREADY_ARCHIVED", "existing_prediction_ids": existing}
    return run_cba_prediction_from_trained_model(
        payload, historical_games, database_path=database_path,
        model_dir=model_dir, n_simulations=n_simulations,
        raw_page_content=raw_page_content, code_commit=code_commit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, help="JSON file under data/page-captures")
    parser.add_argument("--first-season", type=int, default=2024)
    parser.add_argument("--last-season", type=int, default=2026)
    parser.add_argument("--request-delay", type=float, default=0.25)
    parser.add_argument("--simulations", type=int, default=200_000)
    parser.add_argument("--database", default=str(ROOT / "data" / "prediction-archive.sqlite3"))
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    args = parser.parse_args()

    capture_path = (ROOT / args.capture).resolve()
    capture_root = (ROOT / "data" / "page-captures").resolve()
    if not capture_path.is_relative_to(capture_root) or not capture_path.is_file():
        raise ValueError("--capture must name an existing JSON file inside data/page-captures")
    payload = json.loads(capture_path.read_text(encoding="utf-8"))
    snapshot = validate_page_snapshot(payload)
    if snapshot.sport != "cba":
        raise ValueError("capture sport must be cba")

    cache_path = ROOT / "data" / "training" / "games.jsonl"
    games = (load_cached_games(cache_path, "cba") if cache_path.exists()
             else fetch_games("cba", args.first_season, args.last_season, args.request_delay))
    result = run_capture_payload(
        payload, games, database_path=args.database, model_dir=args.model_dir,
        n_simulations=args.simulations,
        raw_page_content=payload.get("raw_excerpt"),
        code_commit=os.getenv("CODE_COMMIT"),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
