"""Football frozen-line settlement and chronological evaluation helpers."""
from __future__ import annotations
from datetime import datetime
import math
from typing import Any


def _dt(x):
    return datetime.fromisoformat(x.replace("Z", "+00:00"))


def chronological_walk_forward(records: list[dict[str, Any]], train_fraction: float = .7):
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    ordered = sorted(records, key=lambda x: _dt(x["event_time"]))
    if len(ordered) < 2:
        raise ValueError("at least two events required")
    cut = max(1, min(len(ordered)-1, int(len(ordered)*train_fraction)))
    return {"train": ordered[:cut], "test": ordered[cut:]}


def _split_quarter_line(line: float) -> tuple[float, ...]:
    doubled = float(line) * 2.0
    if abs(doubled - round(doubled)) <= 1e-9:
        return (float(line),)
    if abs(float(line) * 4.0 - round(float(line) * 4.0)) > 1e-9:
        raise ValueError("line must use 0.25-point increments")
    return (math.floor(doubled) / 2.0, math.ceil(doubled) / 2.0)


def _combine(outcomes: list[str]) -> str:
    if all(x == "win" for x in outcomes): return "win"
    if all(x == "loss" for x in outcomes): return "loss"
    if all(x == "push" for x in outcomes): return "push"
    if "win" in outcomes and "push" in outcomes and "loss" not in outcomes: return "half_win"
    if "loss" in outcomes and "push" in outcomes and "win" not in outcomes: return "half_loss"
    return "push"


def settle_football(market: str, selection: str, line: float | None,
                    home_score: int, away_score: int) -> str:
    """Settle 1X2, Asian handicap and totals using the frozen normalized home line."""
    if min(home_score, away_score) < 0:
        raise ValueError("scores cannot be negative")
    if market == "1x2":
        actual = "HOME" if home_score > away_score else "AWAY" if away_score > home_score else "DRAW"
        if selection not in {"HOME", "DRAW", "AWAY"}:
            raise ValueError("1x2 selection must be HOME, DRAW or AWAY")
        return "win" if selection == actual else "loss"
    if market not in {"total", "asian_handicap"}:
        raise ValueError("supported settlement markets: 1x2, asian_handicap, total")
    if line is None:
        raise ValueError("line settlement requires frozen line")
    if market == "total" and selection not in {"OVER", "UNDER"}:
        raise ValueError("total selection must be OVER or UNDER")
    if market == "asian_handicap" and selection not in {"HOME", "AWAY"}:
        raise ValueError("asian handicap selection must be HOME or AWAY")

    outcomes = []
    for part in _split_quarter_line(float(line)):
        if market == "total":
            value = home_score + away_score - part
            outcome = "push" if abs(value) <= 1e-9 else (
                "win" if ((value > 0) == (selection == "OVER")) else "loss"
            )
        else:
            value = home_score + part - away_score
            outcome = "push" if abs(value) <= 1e-9 else (
                "win" if ((value > 0) == (selection == "HOME")) else "loss"
            )
        outcomes.append(outcome)
    return _combine(outcomes)


def evaluate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = {"win", "loss", "half_win", "half_loss", "push"}
    bets = [r for r in records if r.get("settlement") in valid
            and r.get("selection") != "NO_BET" and r.get("odds") is not None]
    decisive = [r for r in bets if r["settlement"] != "push"]
    wins = sum(r["settlement"] in {"win", "half_win"} for r in decisive)
    losses = sum(r["settlement"] in {"loss", "half_loss"} for r in decisive)
    units = []
    brier = []
    logloss = []
    for r in bets:
        status = r["settlement"]
        odds = float(r["odds"])
        units.append(odds - 1 if status == "win" else
                     (odds - 1) / 2 if status == "half_win" else
                     -.5 if status == "half_loss" else -1 if status == "loss" else 0)
        p = r.get("conditional_probability")
        if p is not None and status in {"win", "loss"}:
            p = min(max(float(p), 1e-12), 1-1e-12)
            y = float(status == "win")
            brier.append((p-y)**2)
            logloss.append(-(y*math.log(p)+(1-y)*math.log(1-p)))
    equity = peak = 1.0
    drawdown = 0.0
    for ret in units:
        equity += ret
        peak = max(peak, equity)
        if peak > 0:
            drawdown = max(drawdown, (peak-equity)/peak)
    return {
        "bet_count": len(bets), "decisive_count": len(decisive),
        "wins": wins, "losses": losses,
        "half_wins": sum(r["settlement"] == "half_win" for r in bets),
        "half_losses": sum(r["settlement"] == "half_loss" for r in bets),
        "pushes": sum(r["settlement"] == "push" for r in bets),
        "win_rate": wins / len(decisive) if decisive else None,
        "net_units": sum(units), "roi": sum(units)/len(bets) if bets else None,
        "max_drawdown": drawdown if bets else None,
        "brier_score": sum(brier)/len(brier) if brier else None,
        "log_loss": sum(logloss)/len(logloss) if logloss else None,
        "calibration_sample_count": len(brier),
    }
