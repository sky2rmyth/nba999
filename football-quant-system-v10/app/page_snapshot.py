"""Football-only page snapshot validation and market direction normalization."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any
from .competition import classify_competition


class SnapshotError(ValueError):
    pass


@dataclass(frozen=True)
class MarketSnapshot:
    market: str
    line: float | None
    odds_home: float | None = None
    odds_draw: float | None = None
    odds_away: float | None = None
    odds_over: float | None = None
    odds_under: float | None = None
    odds_yes: float | None = None
    odds_no: float | None = None
    source_label: str | None = None
    source_company: str | None = None
    raw_line: float | None = None
    source_row: tuple[str, ...] = ()
    period: str = "full_match"
    timing: str = "live"
    direction_verified: bool = False


@dataclass(frozen=True)
class PageSnapshot:
    snapshot_id: str
    sport: str
    competition: str
    competition_classification: dict[str, Any]
    season: str | None
    stage: str | None
    leg: str | None
    neutral_venue: bool | None
    venue: str | None
    event_id: str
    event_time: str
    captured_at: str
    home_team: str
    away_team: str
    markets: tuple[MarketSnapshot, ...]
    source_url: str | None = None
    raw_excerpt: str | None = None
    missing_fields: tuple[str, ...] = ()
    historical_results: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["markets"] = [asdict(x) for x in self.markets]
        data["missing_fields"] = list(self.missing_fields)
        return data


def normalize_home_handicap(home_team: str, away_team: str,
                            favorite_team: str, points: float) -> float:
    """Return home_handicap added to home goals: negative means home gives goals."""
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
    missing = [k for k in required if payload.get(k) in (None, "", [])]
    if missing:
        raise SnapshotError("missing required fields: " + ", ".join(missing))
    if str(payload["sport"]).lower() not in {"football", "soccer"}:
        raise SnapshotError("Football package accepts football snapshots only")
    if payload["home_team"] == payload["away_team"]:
        raise SnapshotError("home_team and away_team must differ")
    markets = []
    allowed = {"1x2", "total", "asian_handicap", "btts"}
    for item in payload["markets"]:
        market = str(item.get("market", "")).lower()
        if market not in allowed:
            raise SnapshotError(f"unsupported football market: {market}")
        line = item.get("line")
        if market in {"total", "asian_handicap"} and line is None:
            raise SnapshotError(f"{market} requires a line")
        if market in {"1x2", "btts"} and line is not None:
            raise SnapshotError(f"{market} does not use a line")
        for key in ("odds_home", "odds_draw", "odds_away", "odds_over",
                    "odds_under", "odds_yes", "odds_no"):
            value = item.get(key)
            if value is not None and float(value) <= 1.0:
                raise SnapshotError("decimal odds must be greater than 1.0")
        timing = str(item.get("timing", "live")).lower()
        if timing not in {"opening", "live", "closing"}:
            raise SnapshotError("timing must be opening, live or closing")
        verified = item.get("direction_verified", False)
        if not isinstance(verified, bool):
            raise SnapshotError("direction_verified must be boolean")
        markets.append(MarketSnapshot(
            market=market, line=None if line is None else float(line),
            odds_home=item.get("odds_home"), odds_draw=item.get("odds_draw"),
            odds_away=item.get("odds_away"), odds_over=item.get("odds_over"),
            odds_under=item.get("odds_under"), odds_yes=item.get("odds_yes"),
            odds_no=item.get("odds_no"), source_label=item.get("source_label"),
            source_company=item.get("source_company"),
            raw_line=None if item.get("raw_line") is None else float(item["raw_line"]),
            source_row=tuple(item.get("source_row", ())),
            period=str(item.get("period", "full_match")),
            timing=timing, direction_verified=verified))
    return PageSnapshot(
        snapshot_id=str(payload["snapshot_id"]), sport="football",
        competition=str(payload["competition"]),
        competition_classification=classify_competition(str(payload["competition"]), competition_code=payload.get("competition_code")),
        season=payload.get("season"), stage=payload.get("stage"), leg=payload.get("leg"),
        neutral_venue=payload.get("neutral_venue"), venue=payload.get("venue"),
        event_id=str(payload["event_id"]),
        event_time=str(payload["event_time"]),
        captured_at=str(payload.get("captured_at") or datetime.now(timezone.utc).isoformat()),
        home_team=str(payload["home_team"]), away_team=str(payload["away_team"]),
        markets=tuple(markets), source_url=payload.get("source_url"),
        raw_excerpt=payload.get("raw_excerpt"),
        missing_fields=tuple(payload.get("missing_fields", ())),
        historical_results=tuple(payload.get("historical_results", ())))
