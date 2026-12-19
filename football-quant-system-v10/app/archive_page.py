"""Archive normalized football bookmaker observations and page-reported results."""
from __future__ import annotations
from typing import Any

from .dataset_store import FootballDatasetStore
from .page_snapshot import validate_page_snapshot


def archive_football_snapshot(
    snapshot_payload: dict[str, Any], *, database_path: str,
    raw_page_content: str | None = None,
) -> dict[str, Any]:
    """Validate and archive a structured football page extraction without prediction."""
    snapshot = validate_page_snapshot(snapshot_payload)
    normalized = snapshot.to_dict()
    store = FootballDatasetStore(database_path)
    digest = store.save_snapshot(normalized, raw_page_content or snapshot_payload.get("raw_excerpt"))
    return {
        "status": "ARCHIVED",
        "sport": "football",
        "event_id": snapshot.event_id,
        "snapshot_id": snapshot.snapshot_id,
        "home_team": snapshot.home_team,
        "away_team": snapshot.away_team,
        "market_observations_saved": store.market_observation_count(),
        "historical_results_saved": store.historical_result_count(),
        "raw_sha256": digest,
        "missing_fields": list(snapshot.missing_fields),
        "archive_counts": store.counts(),
    }
