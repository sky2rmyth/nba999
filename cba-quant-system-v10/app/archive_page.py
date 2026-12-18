"""Archive Titan007 CBA page snapshots and all bookmaker market observations."""
from __future__ import annotations

from typing import Any
from .dataset_store import DatasetStore
from .page_snapshot import validate_page_snapshot
from .titan007_parser import parse_titan007_cba_analysis


def archive_titan007_cba_page(
    page_html: str,
    *,
    event_id: str,
    source_url: str,
    database_path: str,
    captured_at: str | None = None,
    snapshot_id: str | None = None,
    home_team: str | None = None,
    away_team: str | None = None,
) -> dict[str, Any]:
    """Parse, validate and append a raw page plus bookmaker opening/live odds."""
    payload = parse_titan007_cba_analysis(
        page_html, event_id=event_id, source_url=source_url,
        captured_at=captured_at, snapshot_id=snapshot_id,
        home_team=home_team, away_team=away_team,
    )
    snapshot = validate_page_snapshot(payload)
    normalized = snapshot.to_dict()
    # Keep the parser's direction cross-check audit with the archived snapshot.
    normalized["direction_audit"] = payload.get("direction_audit", {})
    store = DatasetStore(database_path)
    digest = store.save_snapshot(normalized, page_html)
    observations = store.export_market_observations()
    return {
        "status": "ARCHIVED",
        "sport": "cba",
        "event_id": snapshot.event_id,
        "snapshot_id": snapshot.snapshot_id,
        "home_team": snapshot.home_team,
        "away_team": snapshot.away_team,
        "event_time": snapshot.event_time,
        "raw_sha256": digest,
        "market_observations_saved": sum(
            1 for row in observations if row["snapshot_id"] == snapshot.snapshot_id
        ),
        "historical_results_saved": sum(
            1 for row in store.export_historical_results()
            if row["snapshot_id"] == snapshot.snapshot_id
        ),
        "direction_verified": all(
            m.direction_verified for m in snapshot.markets if m.market == "spread"
        ),
        "direction_audit": payload.get("direction_audit", {}),
        "missing_fields": list(snapshot.missing_fields),
        "dataset_counts": store.dataset_counts(),
    }

def archive_cba_snapshot_payload(
    snapshot_payload: dict[str, Any],
    *,
    database_path: str,
    raw_page_content: str | None = None,
) -> dict[str, Any]:
    """Import an already-extracted, validated CBA snapshot JSON into SQLite."""
    snapshot = validate_page_snapshot(snapshot_payload)
    normalized = snapshot.to_dict()
    store = DatasetStore(database_path)
    digest = store.save_snapshot(
        normalized, raw_page_content or snapshot_payload.get("raw_excerpt")
    )
    observations = store.export_market_observations()
    historical = store.export_historical_results()
    return {
        "status": "ARCHIVED",
        "sport": "cba",
        "event_id": snapshot.event_id,
        "snapshot_id": snapshot.snapshot_id,
        "raw_sha256": digest,
        "market_observations_saved": sum(
            1 for row in observations if row["snapshot_id"] == snapshot.snapshot_id
        ),
        "historical_results_saved": sum(
            1 for row in historical if row["snapshot_id"] == snapshot.snapshot_id
        ),
        "direction_verified": all(
            m.direction_verified for m in snapshot.markets if m.market == "spread"
        ),
        "direction_audit": snapshot.direction_audit or {},
        "missing_fields": list(snapshot.missing_fields),
        "dataset_counts": store.dataset_counts(),
    }

