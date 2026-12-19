"""Rebuild NBA V11 pregame probabilities on licensed historical closing odds.

Uses the production V11 rolling-form/Elo feature builder, standardized Ridge
score models, paired chronological residuals and empirical-score simulator.
One Bet365 quote per event-market is used; no bookmaker-row replication.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.train_history import final, game_time
from app.v11_research import (
    build_live_score_features,
    build_pregame_score_examples,
    fit_v11_ridge_score_models,
)
from app.market_simulation import simulate_markets
from app.evaluation import settle_prediction
from app.v11_calibration_audit import audit_market


def read_csv(path: str) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def no_vig(prices: dict[str, float], selection: str) -> float:
    implied = {key: 1.0 / value for key, value in prices.items()}
    return implied[selection] / sum(implied.values())


def run(events_csv: str, odds_csv: str, output_dir: str,
        simulations: int = 10000) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_events = read_csv(events_csv)
    historical_games = []
    events_by_id = {}
    for row in raw_events:
        event_id = str(row["event_id"])
        event = {
            "id": event_id, "datetime": row["kickoff_utc"], "status": "Final",
            "home_team": row["home_team"], "visitor_team": row["away_team"],
            "home_team_score": float(row["home_score"]),
            "visitor_team_score": float(row["away_score"]),
        }
        historical_games.append(event)
        events_by_id[event_id] = event
    historical_games.sort(key=game_time)

    odds_rows = read_csv(odds_csv)
    by_event_market: dict[tuple[str, str], dict[str, Any]] = {}
    for row in odds_rows:
        if str(row.get("bookmaker", "")).casefold() != "bet365":
            continue
        key = (str(row["event_id"]), str(row["market"]).casefold())
        if key in by_event_market:
            raise ValueError(f"duplicate Bet365 event-market quote: {key}")
        by_event_market[key] = row

    predictions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skips: dict[str, int] = defaultdict(int)
    model_version = "NBA-V11-RIDGE-ELO-EXPERIMENTAL"

    for event_id, target in sorted(events_by_id.items(), key=lambda item: game_time(item[1])):
        target_time = game_time(target)
        pregame = [g for g in historical_games if final(g) and game_time(g) < target_time]
        try:
            x_rows, home_y, away_y, _ = build_pregame_score_examples(
                pregame, include_elo=True
            )
            if len(x_rows) < 150:
                skips["insufficient_training_rows"] += 1
                continue
            home_model, away_model, home_std, away_std, corr, fit_metrics, residual_pairs = (
                fit_v11_ridge_score_models(x_rows, home_y, away_y, alpha=10.0)
            )
            live_x, feature_audit = build_live_score_features(
                historical_games, target["home_team"], target["visitor_team"],
                target_time.isoformat(), home_advantage=65.0
            )
            expected_home = float(home_model.predict(live_x)[0])
            expected_away = float(away_model.predict(live_x)[0])
        except (ValueError, KeyError):
            skips["feature_or_model_fit_failure"] += 1
            continue

        home_score, away_score = int(target["home_team_score"]), int(target["visitor_team_score"])
        for market_key, market_name in (
            ("ml", "moneyline"), ("spread", "spread"), ("totals", "total")
        ):
            quote = by_event_market.get((event_id, market_key))
            if quote is None:
                continue
            line = as_float(quote.get("line"))
            home_spread = line if market_name == "spread" else 0.0
            total_line = line if market_name == "total" else 0.0
            sim = simulate_markets(
                event_id, model_version, expected_home, expected_away,
                home_std, away_std, home_spread, total_line,
                correlation=corr, n_simulations=simulations,
                residual_pairs=residual_pairs,
            )
            if market_name == "moneyline":
                prices = {"HOME": float(quote["price_home"]), "AWAY": float(quote["price_away"])}
                probs = {"HOME": float(sim["home_win_probability"]),
                         "AWAY": float(sim["away_win_probability"])}
                pick = max(probs, key=probs.get)
                actual = "HOME" if home_score > away_score else "AWAY"
                settlement = "win" if pick == actual else "loss"
            elif market_name == "spread":
                prices = {"HOME": float(quote["price_home"]), "AWAY": float(quote["price_away"])}
                home_win = float(sim["home_cover_probability"])
                home_loss = float(sim["home_loss_probability"])
                away_win = float(sim["away_cover_probability"])
                away_loss = float(sim["away_loss_probability"])
                probs = {
                    "HOME": home_win / (home_win + home_loss) if home_win + home_loss else 0.5,
                    "AWAY": away_win / (away_win + away_loss) if away_win + away_loss else 0.5,
                }
                pick = max(probs, key=probs.get)
                settlement = settle_prediction("spread", pick, line, home_score, away_score)
            else:
                prices = {"OVER": float(quote["price_over"]), "UNDER": float(quote["price_under"])}
                over_win, over_loss = float(sim["over_probability"]), float(sim["over_loss_probability"])
                under_win, under_loss = float(sim["under_probability"]), float(sim["under_loss_probability"])
                probs = {
                    "OVER": over_win / (over_win + over_loss) if over_win + over_loss else 0.5,
                    "UNDER": under_win / (under_win + under_loss) if under_win + under_loss else 0.5,
                }
                pick = max(probs, key=probs.get)
                settlement = settle_prediction("total", pick, line, home_score, away_score)

            # Push and split-line settlements are retained in the audit counts
            # but excluded from binary calibration labels.
            if settlement not in {"win", "loss"}:
                skips[f"{market_name}_push_or_split"] += 1
                continue
            predictions[market_name].append({
                "event_id": event_id, "event_time": target_time.isoformat(),
                "market": market_name, "probability": probs[pick],
                "market_probability": no_vig(prices, pick),
                "outcome": int(settlement == "win"), "odds": prices[pick],
                "selection": pick, "settlement": settlement,
                "line": line, "training_rows": len(x_rows),
                "residual_rows": len(residual_pairs),
            })

    reports = {}
    jsonl_lines = []
    for market, rows in sorted(predictions.items()):
        rows.sort(key=lambda r: (r["event_time"], r["event_id"]))
        reports[market] = audit_market(rows, train_fraction=0.70, min_train=100, min_test=50)
        jsonl_lines.extend(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows)
    (out / "v11-calibration-input.jsonl").write_text(
        "\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8"
    )
    report = {
        "sport": "nba", "model_version": model_version,
        "history_source": "licensed historical odds artifact event scores; partial 2025-26 season only",
        "odds_source": "Odds-API.io Historical Closing Odds Sample v1.1.0, CC BY 4.0",
        "history_events": len(historical_games),
        "bet365_event_market_quotes": len(by_event_market),
        "v11_predictions_by_market": {k: len(v) for k, v in predictions.items()},
        "simulation_count_per_market_event": simulations,
        "skips": dict(skips), "markets": reports,
        "promotion": "NOT_PROMOTED: partial season only; research-only, no player/lineup inputs, closing prices only",
        "warnings": [
            "The event history begins 2025-12-09; no earlier seasons were included.",
            "Each prediction is reconstructed strictly from earlier completed games; same-timestamp games are excluded.",
            "One Bet365 quote per event-market is used; bookmaker rows are not independent samples.",
            "Push and half-win/half-loss outcomes are excluded from binary calibration.",
            "10,000 simulations are used for this research reconstruction; production default is 200,000.",
        ],
    }
    (out / "v11-calibration-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--odds-csv", required=True)
    parser.add_argument("--output-dir", default="data/training")
    parser.add_argument("--simulations", type=int, default=10000)
    args = parser.parse_args()
    print(json.dumps(run(args.events_csv, args.odds_csv, args.output_dir, args.simulations),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
