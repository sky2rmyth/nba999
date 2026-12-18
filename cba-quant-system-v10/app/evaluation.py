"""CBA V10 historical settlement, chronological validation and scorecard metrics.

Metrics are calculated only from supplied, settled records. This module does not
fetch or fabricate historical games, closing lines, or missing labels.
"""
from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Iterable


VALID_SELECTIONS = {"HOME", "AWAY", "OVER", "UNDER", "NO_BET"}


def settle_prediction(market: str, selection: str, line: float,
                      home_score: float, away_score: float,
                      tolerance: float = 1e-9) -> str:
    """Settle using the frozen prediction line, never a later market line."""
    if market not in {"spread", "total"}:
        raise ValueError("only spread and total settlement are supported")
    if selection not in VALID_SELECTIONS:
        raise ValueError("unsupported selection")
    if selection == "NO_BET":
        return "void"
    allowed = {"spread": {"HOME", "AWAY"}, "total": {"OVER", "UNDER"}}
    if selection not in allowed[market]:
        raise ValueError("selection does not belong to the specified market")
    if market == "spread":
        home_margin_with_line = home_score + line - away_score
        if abs(home_margin_with_line) <= tolerance:
            return "push"
        home_wins = home_margin_with_line > 0
        return "win" if (home_wins == (selection == "HOME")) else "loss"
    total = home_score + away_score
    if abs(total - line) <= tolerance:
        return "push"
    over_wins = total > line
    return "win" if (over_wins == (selection == "OVER")) else "loss"


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def chronological_walk_forward(records: Iterable[dict[str, Any]],
                               train_fraction: float = 0.7,
                               min_train: int = 1) -> dict[str, list[dict[str, Any]]]:
    """Split unique event-time records chronologically; never random-shuffle."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    ordered = sorted(records, key=lambda r: _parse_time(r["event_time"]))
    if len(ordered) <= min_train:
        raise ValueError("not enough chronological records for a holdout")
    split = max(min_train, min(len(ordered)-1, int(len(ordered)*train_fraction)))
    train, test = ordered[:split], ordered[split:]
    if _parse_time(train[-1]["event_time"]) > _parse_time(test[0]["event_time"]):
        raise ValueError("walk-forward temporal leakage detected")
    return {"train": train, "test": test}


def _max_drawdown(returns: list[float]) -> float:
    equity = peak = 1.0
    max_dd = 0.0
    for value in returns:
        equity *= 1.0 + value
        peak = max(peak, equity)
        if peak > 0:
            max_dd = max(max_dd, (peak - equity) / peak)
    return max_dd


def evaluate_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate records with prediction, settlement and optional closing_line.

    Each record contains prediction fields plus settlement_status and scores.
    For calibration, pushes are excluded and probabilities are conditioned on
    no-push outcomes. ROI is unit-stake flat betting at the captured decimal odds.
    CLV is reported only where a comparable closing line is explicitly supplied.
    """
    rows = list(records)
    settled = [r for r in rows if r.get("settlement_status") in {"win", "loss", "push"}]
    bets = [r for r in settled if r.get("selection") in {"HOME", "AWAY", "OVER", "UNDER"}
            and r.get("odds") is not None and r["settlement_status"] != "push"]
    wins = sum(r["settlement_status"] == "win" for r in bets)
    losses = sum(r["settlement_status"] == "loss" for r in bets)
    returns = []
    brier, logloss = [], []
    clv_values = []
    for r in bets:
        won = r["settlement_status"] == "win"
        returns.append(float(r["odds"]) - 1.0 if won else -1.0)
        p = r.get("conditional_probability")
        if p is not None:
            p = min(max(float(p), 1e-12), 1-1e-12)
            y = 1.0 if won else 0.0
            brier.append((p-y)**2)
            logloss.append(-(y*math.log(p)+(1-y)*math.log(1-p)))
    # CLV is independent of match outcome, so include pushes as well as wins/losses.
    for r in settled:
        if r.get("selection") not in {"HOME", "AWAY", "OVER", "UNDER"}:
            continue
        close = r.get("closing_line")
        if close is not None:
            market, selection, entry = r["market"], r["selection"], float(r["line"])
            close = float(close)
            if market == "spread":
                clv_values.append((entry-close) if selection == "HOME" else (close-entry))
            elif market == "total":
                clv_values.append((close-entry) if selection == "OVER" else (entry-close))
    net_units = sum(returns)
    return {
        "record_count": len(rows),
        "settled_count": len(settled),
        "bet_count": len(bets),
        "wins": wins,
        "losses": losses,
        "pushes": sum(r["settlement_status"] == "push" for r in settled),
        "win_rate": wins / len(bets) if bets else None,
        "net_units": net_units,
        "roi": net_units / len(bets) if bets else None,
        "max_drawdown": _max_drawdown(returns) if returns else None,
        "brier_score": sum(brier)/len(brier) if brier else None,
        "log_loss": sum(logloss)/len(logloss) if logloss else None,
        "calibration_sample_count": len(brier),
        "clv_mean_points": sum(clv_values)/len(clv_values) if clv_values else None,
        "clv_sample_count": len(clv_values),
        "note": "ROI assumes flat one-unit stakes; CLV uses only supplied comparable closing lines.",
    }
