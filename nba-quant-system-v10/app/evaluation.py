"""NBA V10 frozen-line settlement and evaluation.

Spread lines are normalized as points added to the home score. Quarter-point
lines are split into two equal stakes, preserving half-win/half-loss outcomes.
"""
from __future__ import annotations

import math
from typing import Any, Iterable


def split_line(line: float) -> tuple[float, ...]:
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


def settle_prediction(market: str, selection: str, line: float,
                      home_score: float, away_score: float) -> str:
    if market not in {"spread", "total"}:
        raise ValueError("supported markets: spread, total")
    allowed = {"spread": {"HOME", "AWAY"}, "total": {"OVER", "UNDER"}}
    if selection == "NO_BET":
        return "void"
    if selection not in allowed[market]:
        raise ValueError("selection does not belong to the specified market")
    outcomes = []
    for part in split_line(float(line)):
        if market == "spread":
            value = float(home_score) + part - float(away_score)
            outcome = "push" if abs(value) <= 1e-9 else (
                "win" if ((value > 0) == (selection == "HOME")) else "loss")
        else:
            value = float(home_score) + float(away_score) - part
            outcome = "push" if abs(value) <= 1e-9 else (
                "win" if ((value > 0) == (selection == "OVER")) else "loss")
        outcomes.append(outcome)
    return _combine(outcomes)


def evaluate_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    valid = {"win", "loss", "push", "half_win", "half_loss"}
    bets = [r for r in records if r.get("settlement_status") in valid
            and r.get("selection") in {"HOME", "AWAY", "OVER", "UNDER"}
            and r.get("odds") is not None]
    returns = []
    brier = []
    logloss = []
    for r in bets:
        status, odds = r["settlement_status"], float(r["odds"])
        returns.append(odds-1 if status == "win" else
                       (odds-1)/2 if status == "half_win" else
                       -.5 if status == "half_loss" else -1 if status == "loss" else 0)
        p = r.get("conditional_probability")
        if p is not None and status in {"win", "loss"}:
            p = min(max(float(p), 1e-12), 1-1e-12)
            y = float(status == "win")
            brier.append((p-y)**2)
            logloss.append(-(y*math.log(p)+(1-y)*math.log(1-p)))
    equity = peak = 1.0
    drawdown = 0.0
    for ret in returns:
        equity *= 1.0 + ret
        peak = max(peak, equity)
        if peak > 0: drawdown = max(drawdown, (peak-equity)/peak)
    wins = sum(r["settlement_status"] in {"win", "half_win"} for r in bets)
    losses = sum(r["settlement_status"] in {"loss", "half_loss"} for r in bets)
    net = sum(returns)
    return {
        "bet_count": len(bets), "wins": wins, "losses": losses,
        "pushes": sum(r["settlement_status"] == "push" for r in bets),
        "half_wins": sum(r["settlement_status"] == "half_win" for r in bets),
        "half_losses": sum(r["settlement_status"] == "half_loss" for r in bets),
        "win_rate": wins/(wins+losses) if wins+losses else None,
        "net_units": net, "roi": net/len(bets) if bets else None,
        "max_drawdown": drawdown if returns else None,
        "brier_score": sum(brier)/len(brier) if brier else None,
        "log_loss": sum(logloss)/len(logloss) if logloss else None,
        "calibration_sample_count": len(brier),
        "note": "Quarter lines split into two equal stakes; calibration excludes split outcomes."
    }
