"""V11 chronological probability calibration audit (research only).

Input JSONL schema per unique event-market:
event_id,event_time,market,probability,outcome[,market_probability,odds]
outcome is 0/1 or loss/win. One row per event_id+market. No bookmaker-row
pseudo-replication: aggregate prices before exporting this audit input.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def _time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("event_time must include a timezone")
    return parsed


def _outcome(value: Any) -> int:
    if value in (1, True, "1", "win", "WIN", "W"):
        return 1
    if value in (0, False, "0", "loss", "LOSS", "L"):
        return 0
    raise ValueError(f"unsupported binary outcome: {value!r}")


def _clip(p: float) -> float:
    return min(max(float(p), 1e-6), 1.0 - 1e-6)


def _logit(p: float) -> float:
    p = _clip(p)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -700.0))
    return z / (1.0 + z)


def _fit_platt(rows: list[dict[str, Any]]) -> tuple[float, float]:
    """Fit y ~ sigmoid(intercept + slope * logit(p)) by Newton updates."""
    xs = [_logit(r["probability"]) for r in rows]
    ys = [r["outcome"] for r in rows]
    a, b = 0.0, 1.0
    for _ in range(100):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, y in zip(xs, ys):
            q = _sigmoid(a + b * x)
            w = max(q * (1.0 - q), 1e-9)
            error = q - y
            g0 += error
            g1 += error * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
        h00 += 1e-6
        h11 += 1e-6
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        a -= da
        b -= db
        if max(abs(da), abs(db)) < 1e-8:
            break
    return a, b


def _scores(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    if not rows:
        return {"brier": None, "log_loss": None, "ece": None, "n": 0}
    ps = [_clip(r[field]) for r in rows]
    ys = [r["outcome"] for r in rows]
    brier = sum((p-y)**2 for p, y in zip(ps, ys)) / len(rows)
    logloss = -sum(y*math.log(p)+(1-y)*math.log(1-p)
                   for p, y in zip(ps, ys)) / len(rows)
    bins = [[] for _ in range(10)]
    for p, y in zip(ps, ys):
        bins[min(int(p * 10), 9)].append((p, y))
    ece = sum(len(bucket) / len(rows) *
              abs(sum(p for p, _ in bucket) / len(bucket) -
                  sum(y for _, y in bucket) / len(bucket))
              for bucket in bins if bucket)
    return {"brier": brier, "log_loss": logloss, "ece": ece, "n": len(rows)}


def audit_market(records: list[dict[str, Any]], *, train_fraction: float = 0.70,
                 min_train: int = 100, min_test: int = 50) -> dict[str, Any]:
    if not 0.5 <= train_fraction < 0.9:
        raise ValueError("train_fraction must be in [0.5, 0.9)")
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in records:
        row = dict(raw)
        row["event_id"] = str(row["event_id"])
        row["market"] = str(row["market"]).lower()
        row["event_time_parsed"] = _time(row["event_time"])
        row["probability"] = _clip(float(row["probability"]))
        row["outcome"] = _outcome(row["outcome"])
        key = (row["event_id"], row["market"])
        if key in unique:
            raise ValueError(f"duplicate event-market row: {key}")
        if row.get("market_probability") not in (None, ""):
            row["market_probability"] = _clip(float(row["market_probability"]))
        if row.get("odds") not in (None, ""):
            row["odds"] = float(row["odds"])
            if row["odds"] <= 1.0:
                raise ValueError("decimal odds must be > 1")
        unique[key] = row
    ordered = sorted(unique.values(), key=lambda r: (r["event_time_parsed"], r["event_id"]))
    split = int(len(ordered) * train_fraction)
    train, test = ordered[:split], ordered[split:]
    result: dict[str, Any] = {
        "market": ordered[0]["market"] if ordered else None,
        "event_count": len(ordered), "train_count": len(train), "test_count": len(test),
        "method": "Platt scaling on chronological training period; untouched later test",
        "status": "NOT_CALIBRATED_INSUFFICIENT_SAMPLE",
    }
    if len(train) < min_train or len(test) < min_test:
        result["minimums"] = {"train": min_train, "test": min_test}
        return result
    intercept, slope = _fit_platt(train)
    for row in test:
        row["calibrated"] = _sigmoid(intercept + slope * _logit(row["probability"]))
    raw_rows = [{**r, "raw": r["probability"]} for r in test]
    report = {
        "raw_model": _scores(raw_rows, "raw"),
        "platt_calibrated": _scores(test, "calibrated"),
    }
    market_rows = [r for r in test if r.get("market_probability") is not None]
    report["no_vig_market"] = (_scores(
        [{**r, "market": r["market_probability"]} for r in market_rows], "market")
        if market_rows else None)
    # One row per event-market means this resampling is event-clustered.
    # If the input schema is later expanded to multiple rows per event, aggregate
    # within event before resampling; bookmaker rows must never be pseudo-replicates.
    def bootstrap_mean_ci(values: list[float], seed: int) -> list[float] | None:
        if not values:
            return None
        rng = random.Random(seed)
        n = len(values)
        means = []
        for _ in range(2000):
            means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
        means.sort()
        return [means[int(0.025 * (len(means)-1))],
                means[int(0.975 * (len(means)-1))]]

    paired = [r for r in test if r.get("market_probability") is not None]
    if paired:
        brier_deltas = [
            (r["calibrated"] - r["outcome"]) ** 2 -
            (r["market_probability"] - r["outcome"]) ** 2
            for r in paired
        ]
        report["platt_minus_market_brier"] = sum(brier_deltas) / len(brier_deltas)
        report["platt_minus_market_brier_event_bootstrap_95_ci"] = bootstrap_mean_ci(
            brier_deltas, 20261219
        )
    priced = [r for r in test if r.get("odds") is not None]
    if priced:
        returns = [r["odds"] - 1.0 if r["outcome"] else -1.0 for r in priced]
        report["flat_stake_roi"] = sum(returns) / len(returns)
        report["priced_test_count"] = len(priced)
        returns = [r["odds"] - 1.0 if r["outcome"] else -1.0 for r in priced]
        report["flat_stake_roi_event_bootstrap_95_ci"] = bootstrap_mean_ci(
            returns, 20261220
        )
        ev_rows = [r for r in priced if r["calibrated"] * r["odds"] > 1.0]
        ev_returns = [r["odds"] - 1.0 if r["outcome"] else -1.0 for r in ev_rows]
        report["calibrated_ev_filter"] = {
            "threshold": "calibrated_probability * decimal_odds > 1",
            "bet_count": len(ev_rows),
            "flat_stake_roi": sum(ev_returns) / len(ev_returns) if ev_returns else None,
            "event_bootstrap_95_ci": bootstrap_mean_ci(ev_returns, 20261221),
        }
    else:
        report["flat_stake_roi"] = None
        report["priced_test_count"] = 0
    # A calibrator is not promoted by score improvement alone. Require market
    # benchmark, sufficient sample, and a separately reviewed economic test.
    result.update({
        "status": "RESEARCH_ONLY_NOT_PROMOTED",
        "platt_parameters": {"intercept": intercept, "slope": slope},
        "test_metrics": report,
        "promotion_gate": "research-only; paired Brier and flat-stake ROI event-bootstrap intervals are reported; manual promotion review still required",
    })
    return result


def run_file(input_path: str, output_path: str | None = None) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with Path(input_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                grouped[str(row["market"]).lower()].append(row)
    report = {
        "schema_version": "v11-calibration-audit-1",
        "sport": Path(input_path).parent.name,
        "markets": {market: audit_market(rows) for market, rows in sorted(grouped.items())},
        "warning": "Research audit only. No calibration is automatically promoted to production.",
    }
    if output_path:
        Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_jsonl")
    parser.add_argument("--output")
    args = parser.parse_args()
    print(json.dumps(run_file(args.input_jsonl, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
