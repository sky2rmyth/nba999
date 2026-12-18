"""Deterministic helpers for already-extracted Titan007 football fields."""
from typing import Any


def normalize_home_handicap(source_line: float, quoted_team: str, *, direction_verified: bool) -> float:
    """Signed home perspective: negative=home gives; positive=home receives."""
    if not direction_verified:
        raise ValueError("Asian handicap direction is not verified")
    if quoted_team not in {"home", "away"}:
        raise ValueError("quoted_team must be home or away")
    return float(source_line) if quoted_team == "home" else -float(source_line)


def normalize_total_line(value: float | str) -> tuple[float, str]:
    raw = str(value).strip()
    if "/" in raw:
        left, right = raw.split("/", 1)
        return (float(left.strip()) + float(right.strip())) / 2.0, raw
    return float(raw), raw


def _number(value: Any) -> float | None:
    return None if value is None or value == "" else float(value)


def convert_1x2(bookmaker: str, home: Any, draw: Any, away: Any, *, phase: str,
                period: str = "full_time", source_row: str | None = None) -> dict:
    if phase not in {"opening", "current", "historical"}:
        raise ValueError("invalid phase")
    if period not in {"full_time", "first_half"}:
        raise ValueError("invalid period")
    return {"bookmaker": bookmaker, "period": period, "phase": phase,
            "home": _number(home), "draw": _number(draw), "away": _number(away),
            "source_row": source_row}


def convert_handicap(bookmaker: str, source_line: float, home_price: Any, away_price: Any,
                     *, quoted_team: str, direction_verified: bool, phase: str,
                     period: str = "full_time", source_row: str | None = None) -> dict:
    line = normalize_home_handicap(source_line, quoted_team, direction_verified=direction_verified)
    return {"bookmaker": bookmaker, "period": period, "phase": phase, "home_line": line,
            "home_price": _number(home_price), "away_price": _number(away_price),
            "source_line": str(source_line),
            "source_favorite_side": "home" if line < 0 else "away" if line > 0 else "level",
            "direction_verified": True, "source_row": source_row}


def convert_total(bookmaker: str, source_line: float | str, over_price: Any, under_price: Any,
                  *, phase: str, period: str = "full_time", source_row: str | None = None) -> dict:
    line, raw = normalize_total_line(source_line)
    if phase not in {"opening", "current", "historical"}:
        raise ValueError("invalid phase")
    if period not in {"full_time", "first_half", "corners", "cards"}:
        raise ValueError("invalid period")
    return {"bookmaker": bookmaker, "period": period, "phase": phase, "line": line,
            "over_price": _number(over_price), "under_price": _number(under_price),
            "source_line": raw, "source_row": source_row}
