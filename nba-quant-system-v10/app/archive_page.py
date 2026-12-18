"""Archive-only Titan007 NBA page ingestion."""
from __future__ import annotations
from typing import Any

from .dataset_store import DatasetStore
from .page_snapshot import validate_page_snapshot
from .titan007_parser import parse_titan007_nba_analysis


def archive_titan007_nba_page(
    page_html: str, *, event_id: str, source_url: str, database_path: str,
    captured_at: str | None = None, snapshot_id: str | None = None,
    home_team: str | None = None, away_team: str | None = None,
) -> dict[str, Any]:
    payload = parse_titan007_nba_analysis(
        page_html, event_id=event_id, source_url=source_url,
        captured_at=captured_at, snapshot_id=snapshot_id,
        home_team=home_team, away_team=away_team,
    )
    snapshot = validate_page_snapshot(payload)
    normalized = snapshot.to_dict()
    store = DatasetStore(database_path)
    digest = store.save_snapshot(normalized, page_html)
    return {
        "status": "ARCHIVED", "sport": "nba", "event_id": snapshot.event_id,
        "snapshot_id": snapshot.snapshot_id, "home_team": snapshot.home_team,
        "away_team": snapshot.away_team, "event_time": snapshot.event_time,
        "raw_sha256": digest, "market_observations_saved": store.market_observation_count(),
        "historical_results_saved": store.historical_result_count(),
        "direction_verified": all(m.direction_verified for m in snapshot.markets if m.market == "spread"),
        "direction_audit": payload.get("direction_audit", {}),
        "missing_fields": list(snapshot.missing_fields),
    }
