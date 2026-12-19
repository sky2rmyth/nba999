"""Normalize manually/browser-extracted pregame page data into immutable snapshots."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any

class SnapshotError(ValueError):
    pass

@dataclass(frozen=True)
class MarketSnapshot:
    market: str
    line: float
    home_odds: float | None = None
    away_odds: float | None = None
    over_odds: float | None = None
    under_odds: float | None = None
    direction_verified: bool = False
    source_label: str | None = None
    source_company: str | None = None
    raw_line: float | None = None
    source_row: tuple[str, ...] = ()
    period: str = "full_game"
    timing: str = "live"

@dataclass(frozen=True)
class PageSnapshot:
    snapshot_id: str
    sport: str
    competition: str
    event_id: str
    event_time: str
    captured_at: str
    home_team: str
    away_team: str
    markets: tuple[MarketSnapshot, ...]
    source_url: str | None = None
    source_page_title: str | None = None
    raw_excerpt: str | None = None
    missing_fields: tuple[str, ...] = ()
    direction_audit: dict[str, int] | None = None
    historical_results: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["markets"] = [asdict(m) for m in self.markets]
        result["missing_fields"] = list(self.missing_fields)
        return result

def normalize_favorite_handicap(home_team: str, away_team: str, favorite_team: str, points: float) -> float:
    """home_spread is added to home score; negative means home gives points."""
    if points < 0:
        raise SnapshotError("handicap magnitude must be non-negative")
    if favorite_team == home_team:
        return -float(points)
    if favorite_team == away_team:
        return float(points)
    raise SnapshotError("favorite_team must exactly match a listed team")

def validate_page_snapshot(payload: dict[str, Any]) -> PageSnapshot:
    required = ("snapshot_id", "sport", "competition", "event_id", "event_time",
                "home_team", "away_team", "markets")
    missing = [key for key in required if payload.get(key) in (None, "", [])]
    if missing:
        raise SnapshotError("missing required fields: " + ", ".join(missing))
    if payload["home_team"] == payload["away_team"]:
        raise SnapshotError("home_team and away_team must differ")
    sport = str(payload["sport"]).lower()
    if sport not in {"nba", "cba"}:
        raise SnapshotError("this package accepts NBA/CBA snapshots only")
    markets = []
    for item in payload["markets"]:
        market = str(item.get("market", "")).lower()
        if market not in {"spread", "total", "moneyline"}:
            raise SnapshotError(f"unsupported market: {market}")
        if item.get("line") is None:
            raise SnapshotError(f"{market} market is missing its line")
        for key in ("home_odds", "away_odds", "over_odds", "under_odds"):
            odd = item.get(key)
            if odd is not None and float(odd) <= 1.0:
                raise SnapshotError("decimal odds must be greater than 1.0")
        timing = str(item.get("timing", "live")).lower()
        if timing not in {"opening", "live", "closing"}:
            raise SnapshotError("timing must be opening, live or closing")
        verified = item.get("direction_verified", False)
        if not isinstance(verified, bool):
            raise SnapshotError("direction_verified must be a boolean")
        markets.append(MarketSnapshot(
            market=market, line=float(item["line"]),
            home_odds=item.get("home_odds"), away_odds=item.get("away_odds"),
            over_odds=item.get("over_odds"), under_odds=item.get("under_odds"),
            direction_verified=verified,
            source_label=item.get("source_label"), source_company=item.get("source_company"),
            raw_line=None if item.get("raw_line") is None else float(item["raw_line"]),
            source_row=tuple(item.get("source_row", ())),
            period=str(item.get("period", "full_game")),
            timing=timing))
    return PageSnapshot(
        snapshot_id=str(payload["snapshot_id"]), sport=sport,
        competition=str(payload["competition"]), event_id=str(payload["event_id"]),
        event_time=str(payload["event_time"]),
        captured_at=str(payload.get("captured_at") or datetime.now(timezone.utc).isoformat()),
        home_team=str(payload["home_team"]), away_team=str(payload["away_team"]),
        markets=tuple(markets), source_url=payload.get("source_url"),
        source_page_title=payload.get("source_page_title"),
        raw_excerpt=payload.get("raw_excerpt"),
        missing_fields=tuple(payload.get("missing_fields", ())),
        direction_audit=payload.get("direction_audit"),
        historical_results=tuple(payload.get("historical_results", ())))
