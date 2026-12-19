"""Rebuild Football V11 pre-match probabilities against licensed closing odds.

Uses the exact V11 time-decayed attack/defence fitter and bivariate-Poisson
simulation family. OpenFootball history is loaded from the bundled CC0 CSVs;
the historical closing-odds artifact is downloaded by the dedicated workflow.
Only one Bet365 quote per event-market is used to avoid bookmaker-row replication.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.bundled_history import load_bundled_history
from app.v11_research import (
    bivariate_poisson_matrix,
    dynamic_goal_rates,
    fit_time_weighted_strengths,
)
from app.v11_calibration_audit import audit_market


def team_key(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = re.sub(r"\b(fc|afc|cf|club)\b", " ", value)
    value = re.sub(r"[^\w\s]", " ", value)
    return " ".join(value.split())


def line_parts(line: float) -> tuple[float, ...]:
    doubled = float(line) * 2.0
    if abs(doubled - round(doubled)) <= 1e-9:
        return (float(line),)
    if abs(float(line) * 4.0 - round(float(line) * 4.0)) > 1e-9:
        raise ValueError(f"unsupported Asian line: {line}")
    return (math.floor(doubled) / 2.0, math.ceil(doubled) / 2.0)


def score_market(matrix: list[list[float]], market: str, line: float | None = None):
    home = draw = away = 0.0
    over = under = 0.0
    if market == "1x2":
        for h, row in enumerate(matrix):
            for a, p in enumerate(row):
                if h > a:
                    home += p
                elif h == a:
                    draw += p
                else:
                    away += p
        return {"HOME": home, "DRAW": draw, "AWAY": away}
    if line is None:
        raise ValueError("Asian markets require a line")
    parts = line_parts(line)
    result = {}
    for selection in (("HOME", "AWAY") if market == "asian_handicap" else ("OVER", "UNDER")):
        win = push = loss = 0.0
        for part in parts:
            pw = pp = pl = 0.0
            for h, row in enumerate(matrix):
                for a, probability in enumerate(row):
                    if market == "asian_handicap":
                        value = h + part - a
                        won = value > 0 if selection == "HOME" else value < 0
                        pushed = value == 0
                    else:
                        value = h + a - part
                        won = value > 0 if selection == "OVER" else value < 0
                        pushed = value == 0
                    if pushed:
                        pp += probability
                    elif won:
                        pw += probability
                    else:
                        pl += probability
            win += pw / len(parts)
            push += pp / len(parts)
            loss += pl / len(parts)
        result[selection] = {
            "win": win, "push": push, "loss": loss,
            "conditional_probability": win / (win + loss) if win + loss else 0.5,
        }
    return result


def settle_asian(market: str, selection: str, line: float,
                 home_score: int, away_score: int) -> str:
    outcomes = []
    for part in line_parts(line):
        if market == "asian_handicap":
            value = home_score + part - away_score
            won = value > 0 if selection == "HOME" else value < 0
            pushed = value == 0
        else:
            value = home_score + away_score - part
            won = value > 0 if selection == "OVER" else value < 0
            pushed = value == 0
        outcomes.append("push" if pushed else "win" if won else "loss")
    if all(x == "win" for x in outcomes):
        return "win"
    if all(x == "loss" for x in outcomes):
        return "loss"
    if all(x == "push" for x in outcomes):
        return "push"
    if "win" in outcomes and "push" in outcomes:
        return "half_win"
    if "loss" in outcomes and "push" in outcomes:
        return "half_loss"
    return "push"


def no_vig(prices: dict[str, float], selection: str) -> float:
    implied = {k: 1.0 / float(v) for k, v in prices.items()}
    total = sum(implied.values())
    return implied[selection] / total


def read_odds(path: str) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [r for r in rows if str(r.get("bookmaker", "")).casefold() == "bet365"]
    return selected


def run(odds_csv: str, output_dir: str, data_dir: str = "data") -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Load the complete bundled CC0 history once. Per-event filtering below
    # deliberately excludes the entire target calendar day, as production does.
    all_history = load_bundled_history("ENG_PL", "2027-01-01T00:00:00+00:00", data_dir=data_dir)
    aliases: dict[str, str] = {}
    for game in all_history:
        for name in (game["home_team"], game["away_team"]):
            key = team_key(name)
            if key in aliases and aliases[key] != name:
                raise ValueError(f"ambiguous historical team alias {key}: {aliases[key]} / {name}")
            aliases[key] = name

    odds_rows = read_odds(odds_csv)
    events: dict[str, dict[str, Any]] = {}
    for row in odds_rows:
        events.setdefault(str(row["event_id"]), row)
    predictions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skips: dict[str, int] = defaultdict(int)

    for event_id, row in sorted(events.items(), key=lambda item: (item[1]["kickoff_utc"], item[0])):
        date = str(row["kickoff_utc"])[:10]
        home_key, away_key = team_key(row["home_team"]), team_key(row["away_team"])
        if home_key not in aliases or away_key not in aliases:
            skips["team_alias_unmatched"] += 1
            continue
        home_team, away_team = aliases[home_key], aliases[away_key]
        history = [g for g in all_history if g["event_time"][:10] < date]
        try:
            fitted = fit_time_weighted_strengths(
                history, row["kickoff_utc"], half_life_days=180.0, min_team_games=5
            )
            lh, la = dynamic_goal_rates(
                home_team, away_team, fitted, shrinkage_games=8.0, home_advantage=1.0
            )
            shared = 0.05 * min(lh, la)
            matrix = bivariate_poisson_matrix(
                lh, la, shared_lambda=shared, max_goals=12
            )
        except (ValueError, KeyError):
            skips["insufficient_or_invalid_history"] += 1
            continue

        actual_home, actual_away = int(row["home_score"]), int(row["away_score"])
        # 1X2: one predeclared highest-probability side per fixture.
        if all(row.get(k) not in (None, "") for k in ("price_home", "price_draw", "price_away")):
            probs = score_market(matrix, "1x2")
            pick = max(probs, key=probs.get)
            prices = {
                "HOME": float(row["price_home"]),
                "DRAW": float(row["price_draw"]),
                "AWAY": float(row["price_away"]),
            }
            actual = ("HOME" if actual_home > actual_away else
                      "DRAW" if actual_home == actual_away else "AWAY")
            predictions["1x2"].append({
                "event_id": event_id, "event_time": row["kickoff_utc"],
                "market": "1x2", "probability": probs[pick],
                "market_probability": no_vig(prices, pick), "outcome": int(pick == actual),
                "odds": prices[pick], "selection": pick, "settlement": "win" if pick == actual else "loss",
            })

        # Asian handicap, using the published home-line sign as home goals added.
        if row.get("line") not in (None, "") and all(row.get(k) not in (None, "") for k in ("price_home", "price_away")):
            line = float(row["line"])
            sides = score_market(matrix, "asian_handicap", line)
            pick = max(sides, key=lambda k: sides[k]["conditional_probability"])
            prices = {"HOME": float(row["price_home"]), "AWAY": float(row["price_away"])}
            settlement = settle_asian("asian_handicap", pick, line, actual_home, actual_away)
            side = sides[pick]
            if settlement in {"win", "loss"}:
                predictions["asian_handicap"].append({
                    "event_id": event_id, "event_time": row["kickoff_utc"],
                    "market": "asian_handicap", "probability": side["conditional_probability"],
                    "market_probability": no_vig(prices, pick), "outcome": int(settlement == "win"),
                    "odds": prices[pick], "selection": pick, "settlement": settlement,
                })

        # Totals: exact market line, with quarter lines split into equal half-stakes.
        if row.get("line") not in (None, "") and all(row.get(k) not in (None, "") for k in ("price_over", "price_under")):
            line = float(row["line"])
            sides = score_market(matrix, "total", line)
            pick = max(sides, key=lambda k: sides[k]["conditional_probability"])
            prices = {"OVER": float(row["price_over"]), "UNDER": float(row["price_under"])}
            settlement = settle_asian("total", pick, line, actual_home, actual_away)
            side = sides[pick]
            if settlement in {"win", "loss"}:
                predictions["total"].append({
                    "event_id": event_id, "event_time": row["kickoff_utc"],
                    "market": "total", "probability": side["conditional_probability"],
                    "market_probability": no_vig(prices, pick), "outcome": int(settlement == "win"),
                    "odds": prices[pick], "selection": pick, "settlement": settlement,
                })

    reports = {}
    jsonl_lines = []
    for market, rows in sorted(predictions.items()):
        rows.sort(key=lambda r: (r["event_time"], r["event_id"]))
        reports[market] = audit_market(rows, train_fraction=0.70, min_train=100, min_test=50)
        jsonl_lines.extend(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows)
    (out / "v11-calibration-input.jsonl").write_text("\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8")
    report = {
        "sport": "football", "model_version": "FOOTBALL-V11-TIME-DECAY-BIVARIATE-POISSON",
        "history_source": "bundled OpenFootball CC0 results; competition_id=ENG_PL",
        "odds_source": "Odds-API.io Historical Closing Odds Sample v1.1.0, CC BY 4.0",
        "history_rows": len(all_history), "odds_rows_bet365": len(odds_rows),
        "unique_odds_events": len(events), "predicted_events_by_market": {k: len(v) for k, v in predictions.items()},
        "skips": dict(skips), "markets": reports,
        "promotion": "NOT_PROMOTED: research-only; one-vs-rest directional selection, closing-price sample, limited seasons, no opening-price replay",
        "warnings": [
            "All target-day bundled results are excluded from pre-match history.",
            "Only one Bet365 closing quote per event-market is used; bookmaker rows are not independent samples.",
            "Asian handicap and totals half-win/half-loss/push events are excluded from binary probability calibration.",
            "This report does not prove executable edge or support production calibration promotion.",
        ],
    }
    (out / "v11-calibration-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--odds-csv", required=True)
    parser.add_argument("--output-dir", default="data/training")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    print(json.dumps(run(args.odds_csv, args.output_dir, args.data_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
