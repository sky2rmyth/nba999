"""CBA V10 frozen-line settlement and chronological evaluation helpers.

Quarter-point Asian lines are split into two equal half-stakes. Returned statuses
are win/loss/push/half_win/half_loss; no later market line is used.
"""
from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Iterable


VALID_SELECTIONS = {"HOME", "AWAY", "OVER", "UNDER", "NO_BET"}


def _split_quarter_line(line: float, tolerance: float = 1e-9) -> tuple[float, ...]:
    doubled = float(line) * 2.0
    if abs(doubled - round(doubled)) <= tolerance:
        return (float(line),)
    if abs(float(line) * 4.0 - round(float(line) * 4.0)) > tolerance:
        raise ValueError("line must use 0.25-point increments")
    lower = math.floor(doubled) / 2.0
    upper = math.ceil(doubled) / 2.0
    return (lower, upper)


def _combine_half_stakes(outcomes: list[str]) -> str:
    if all(x == "win" for x in outcomes):
        return "win"
    if all(x == "loss" for x in outcomes):
        return "loss"
    if all(x == "push" for x in outcomes):
        return "push"
    if "win" in outcomes and "push" in outcomes and "loss" not in outcomes:
        return "half_win"
    if "loss" in outcomes and "push" in outcomes and "win" not in outcomes:
        return "half_loss"
    # A split line cannot legitimately produce a full win and full loss at once.
    if "win" in outcomes and "loss" in outcomes:
        return "push"
    return "push"


def settle_prediction(market: str, selection: str, line: float,
                      home_score: float, away_score: float,
                      tolerance: float = 1e-9) -> str:
    """Settle against the frozen line; line is normalized home handicap for spread."""
    if market not in {"spread", "total"}:
        raise ValueError("only spread and total settlement are supported")
    if selection not in VALID_SELECTIONS:
        raise ValueError("unsupported selection")
    if selection == "NO_BET":
        return "void"
    allowed = {"spread": {"HOME", "AWAY"}, "total": {"OVER", "UNDER"}}
    if selection not in allowed[market]:
        raise ValueError("selection does not belong to the specified market")

    outcomes: list[str] = []
    for part in _split_quarter_line(float(line), tolerance):
        if market == "spread":
            value = float(home_score) + part - float(away_score)
            home_wins = value > tolerance
            away_wins = value < -tolerance
            outcome = "push" if not home_wins and not away_wins else (
                "win" if (home_wins == (selection == "HOME")) else "loss"
            )
        else:
            total = float(home_score) + float(away_score)
            outcome = "push" if abs(total - part) <= tolerance else (
                "win" if ((total > part) == (selection == "OVER")) else "loss"
            )
        outcomes.append(outcome)
    return _combine_half_stakes(outcomes)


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
    """Evaluate frozen-line records; quarter-line profits use half-stake settlement."""
    rows = list(records)
    valid = {"win", "loss", "push", "half_win", "half_loss"}
    settled = [r for r in rows if r.get("settlement_status") in valid]
    bets = [r for r in settled if r.get("selection") in {"HOME", "AWAY", "OVER", "UNDER"}
            and r.get("odds") is not None]
    returns: list[float] = []
    brier: list[float] = []
    logloss: list[float] = []
    clv_values: list[float] = []
    for r in bets:
        status = r["settlement_status"]
        odds = float(r["odds"])
        profit = (odds - 1.0 if status == "win" else
                  (odds - 1.0) / 2.0 if status == "half_win" else
                  -0.5 if status == "half_loss" else
                  -1.0 if status == "loss" else 0.0)
        returns.append(profit)
        p = r.get("conditional_probability")
        if p is not None and status in {"win", "loss"}:
            p = min(max(float(p), 1e-12), 1-1e-12)
            y = 1.0 if status == "win" else 0.0
            brier.append((p-y)**2)
            logloss.append(-(y*math.log(p)+(1-y)*math.log(1-p)))
    for r in settled:
        if r.get("selection") not in {"HOME", "AWAY", "OVER", "UNDER"}:
            continue
        close = r.get("closing_line")
        if close is None:
            continue
        market, selection, entry = r["market"], r["selection"], float(r["line"])
        close = float(close)
        if market == "spread":
            clv_values.append((entry-close) if selection == "HOME" else (close-entry))
        elif market == "total":
            clv_values.append((close-entry) if selection == "OVER" else (entry-close))
    wins = sum(r["settlement_status"] in {"win", "half_win"} for r in bets)
    losses = sum(r["settlement_status"] in {"loss", "half_loss"} for r in bets)
    net_units = sum(returns)
    return {
        "record_count": len(rows), "settled_count": len(settled), "bet_count": len(bets),
        "wins": wins, "losses": losses,
        "pushes": sum(r["settlement_status"] == "push" for r in bets),
        "half_wins": sum(r["settlement_status"] == "half_win" for r in bets),
        "half_losses": sum(r["settlement_status"] == "half_loss" for r in bets),
        "win_rate": wins / (wins + losses) if wins + losses else None,
        "net_units": net_units, "roi": net_units / len(bets) if bets else None,
        "max_drawdown": _max_drawdown(returns) if returns else None,
        "brier_score": sum(brier)/len(brier) if brier else None,
        "log_loss": sum(logloss)/len(logloss) if logloss else None,
        "calibration_sample_count": len(brier),
        "clv_mean_points": sum(clv_values)/len(clv_values) if clv_values else None,
        "clv_sample_count": len(clv_values),
        "note": "ROI uses unit stakes; quarter lines split stakes evenly; calibration excludes split outcomes.",
    }
