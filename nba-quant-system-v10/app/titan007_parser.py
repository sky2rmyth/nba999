"""Titan007 NBA analysis-page parser.

The parser keeps every bookmaker's opening/live spread and total observations.
Titan007 basketball convention is retained as raw_line; normalized home_spread
is its negation (negative means home gives points). This mapping is only marked
verified when recent historical ATS rows corroborate the favorite-side sign.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html.parser import HTMLParser
import re
from typing import Any


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.images: list[str] = []
        self.row_links: list[list[str]] = []
        self._links: list[str] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag.lower() == "img":
            alt = attrs.get("alt")
            if alt:
                self.images.append(alt.strip())
        elif tag.lower() == "tr" and self._row is None:
            self._row = []
            self._links = []
        elif tag.lower() == "a" and self._row is not None and attrs.get("href") and self._links is not None:
            self._links.append(attrs["href"])
        elif tag.lower() in {"td", "th"} and self._row is not None and self._cell is None:
            self._cell = []

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._cell is not None:
                self._row.append(" ".join("".join(self._cell).split()))
                self._cell = None
            self.rows.append(self._row)
            self.row_links.append(self._links or [])
            self._row = None
            self._links = None


def _number(value: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", value.replace(",", ""))
    return None if not match else float(match.group(0))


def _score(value: str) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\s*[-:]\s*(\d+)", value)
    return None if not match else (int(match.group(1)), int(match.group(2)))


def _direction_is_corroborated(rows: list[list[str]]) -> tuple[bool, dict[str, int]]:
    """Check historical favorite ATS results against Titan007's signed line."""
    header = None
    checks = []
    for i, row in enumerate(rows):
        joined = "|".join(row)
        if all(token in joined for token in ("分差", "让分盘", "盘路")):
            header = i
            continue
        if header is None or len(row) < 9:
            continue
        score = _score(row[3]) if len(row) > 3 else None
        raw_line = _number(row[7]) if len(row) > 7 else None
        result = row[8].strip() if len(row) > 8 else ""
        if score is None or raw_line is None or result not in {"赢", "输", "走"}:
            continue
        home_margin = score[0] - score[1]
        favorite_margin = home_margin if raw_line > 0 else -home_margin
        expected = "赢" if favorite_margin > abs(raw_line) else (
            "输" if favorite_margin < abs(raw_line) else "走"
        )
        if expected != "走":
            checks.append(expected == result)
    total = len(checks)
    matched = sum(checks)
    return total >= 2 and matched / total >= 0.8, {
        "historical_ats_checks": total,
        "historical_ats_matches": matched,
    }


def _historical_result_rows(
    rows: list[list[str]], row_links: list[list[str]], source_company: str | None
) -> list[dict[str, Any]]:
    """Extract page-reported past scores and associated spread/total result labels."""
    in_history = False
    results: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        joined = "|".join(row)
        if all(token in joined for token in ("比赛时间", "比分", "让分盘", "总分盘")):
            in_history = True
            continue
        if not in_history or len(row) < 12:
            continue
        score = _score(row[3])
        raw_spread = _number(row[7])
        total_points = _number(row[9])
        total_line = _number(row[10])
        if score is None or raw_spread is None or total_points is None or total_line is None:
            continue
        links = row_links[index] if index < len(row_links) else []
        match_id = None
        for link in links:
            match = re.search(r"(?:matchid|[?&]id)=(\d+)", link, flags=re.I)
            if match:
                match_id = match.group(1)
                break
        if not match_id:
            continue
        margin = score[0] - score[1]
        spread_diff = margin - raw_spread
        home_cover = "win" if spread_diff > 0 else ("loss" if spread_diff < 0 else "push")
        total_result = "over" if total_points > total_line else (
            "under" if total_points < total_line else "push"
        )
        results.append({
            "historical_event_id": match_id, "competition": row[0],
            "match_date": row[1], "home_team": row[2], "away_team": row[4],
            "home_score": score[0], "away_score": score[1],
            "total_points": total_points, "raw_spread": raw_spread,
            "normalized_home_spread": -raw_spread, "home_cover_result": home_cover,
            "source_reported_ats": row[8], "total_line": total_line,
            "total_result": total_result, "source_reported_total": row[11],
            "source_company": source_company, "source_row": tuple(row),
        })
    return results


def parse_titan007_nba_analysis(
    page_html: str,
    *,
    event_id: str,
    source_url: str,
    captured_at: str | None = None,
    snapshot_id: str | None = None,
    home_team: str | None = None,
    away_team: str | None = None,
) -> dict[str, Any]:
    """Parse a Titan007 NBA analysis page into an immutable snapshot payload."""
    if not page_html or not event_id:
        raise ValueError("page_html and event_id are required")
    parser = _TableParser()
    parser.feed(page_html)
    rows = parser.rows
    text = re.sub(r"<[^>]+>", " ", page_html)
    text = " ".join(text.split())

    teams = []
    for team in parser.images:
        if team and team not in teams:
            teams.append(team)
    home = home_team or (teams[0] if len(teams) > 0 else None)
    away = away_team or (teams[1] if len(teams) > 1 else None)
    if not home or not away or home == away:
        raise ValueError("could not establish distinct home and away teams from page")

    date_match = re.search(r"(20\d{2}-\d{2}-\d{2}).{0,40}?(\d{1,2}:\d{2})", text)
    if not date_match:
        raise ValueError("could not parse scheduled event date/time")
    date, clock = date_match.groups()
    hour, minute = (int(x) for x in clock.split(":"))
    event_time = f"{date}T{hour:02d}:{minute:02d}:00+08:00"

    captured = captured_at or datetime.now(timezone.utc).isoformat()
    sid = snapshot_id or "titan007-nba-" + event_id + "-" + re.sub(r"[^0-9]", "", captured)
    direction_verified, direction_audit = _direction_is_corroborated(rows)
    selected_options = re.findall(r"<option[^>]*selected[^>]*>([^<]+)</option>", page_html, flags=re.I)
    selected_company = next((x.strip() for x in selected_options if x.strip().endswith("*")), None)
    historical_company = selected_company or (selected_options[0].strip() if selected_options else None)
    historical_results = _historical_result_rows(rows, parser.row_links, historical_company)

    market_header = None
    markets: list[dict[str, Any]] = []
    pending_company = None
    for i, row in enumerate(rows):
        joined = "|".join(row)
        if all(token in joined for token in ("公司", "让分", "大分", "总分", "小分")):
            market_header = i
            pending_company = None
            continue
        if market_header is None:
            continue
        if len(row) >= 8 and row[1] == "初":
            pending_company = row[0] or "unknown"
            values = row[2:8]
            timing = "opening"
        elif len(row) >= 7 and row[0] in {"即时", "即時"} and pending_company:
            values = row[1:7]
            timing = "live"
        else:
            if row and (row[0] in {"联赛积分排名", "对赛往绩", "近期战绩"}):
                market_header = None
            continue
        if len(values) < 6:
            continue
        home_odds = _number(values[0])
        raw_spread = _number(values[1])
        away_odds = _number(values[2])
        over_odds = _number(values[3])
        raw_total = _number(values[4])
        under_odds = _number(values[5])
        if None in (home_odds, raw_spread, away_odds, over_odds, raw_total, under_odds):
            continue
        # Titan007 basketball pages display Hong Kong odds (e.g. 0.90).
        # Convert to decimal odds for the EV engine; raw values remain in source_row.
        home_decimal, away_decimal = home_odds + 1.0, away_odds + 1.0
        over_decimal, under_decimal = over_odds + 1.0, under_odds + 1.0
        common = {
            "source_company": pending_company,
            "source_label": f"Titan007:{pending_company}:HK_ODDS",
            "timing": timing,
            "period": "full_game",
            "direction_verified": direction_verified,
        }
        markets.append({
            **common, "market": "spread", "line": -raw_spread,
            "raw_line": raw_spread, "home_odds": home_decimal,
            "away_odds": away_decimal, "source_row": tuple(row),
        })
        markets.append({
            **common, "market": "total", "line": raw_total,
            "raw_line": raw_total, "over_odds": over_decimal,
            "under_odds": under_decimal, "source_row": tuple(row),
        })
        if timing == "live":
            pending_company = None

    if not markets:
        raise ValueError("no bookmaker opening/live market rows found")
    return {
        "snapshot_id": sid,
        "sport": "nba",
        "competition": "NBA",
        "event_id": str(event_id),
        "event_time": event_time,
        "captured_at": captured,
        "home_team": home,
        "away_team": away,
        "markets": markets,
        "historical_results": historical_results,
        "source_url": source_url,
        "source_page_title": f"{home} vs {away} - Titan007 NBA",
        "raw_excerpt": page_html,
        "missing_fields": ([] if direction_verified else ["spread_direction_not_corroborated"])
            + ([] if historical_results else ["historical_result_rows_not_found"]),
        "direction_audit": direction_audit,
    }
