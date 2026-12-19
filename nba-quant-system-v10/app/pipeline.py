"""NBA V10 score-baseline pipeline: strict pregame features, Monte Carlo, audit archive.

This pipeline intentionally returns NO_BET until historical market labels and
probability calibration are available. Score prediction alone is not a calibrated
ATS/total betting model.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import uuid
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .dataset_store import DatasetStore
from .decision import evaluate_two_sides
from .recommendation_gate import evaluate_direction
from .market_simulation import simulate_markets
from .page_snapshot import validate_page_snapshot
from .train_history import build_live_features, game_time, make_examples, team_name, final


def _fit_score_models(x: np.ndarray, home_y: np.ndarray, away_y: np.ndarray):
    n = len(x)
    cut = int(n * 0.8)
    if cut < 100 or n - cut < 30:
        raise ValueError("insufficient chronological history; require >=100 train and >=30 validation rows")

    def model():
        return HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=2, random_state=42,
        )

    home_validation = model().fit(x[:cut], home_y[:cut])
    away_validation = model().fit(x[:cut], away_y[:cut])
    home_residual = home_y[cut:] - home_validation.predict(x[cut:])
    away_residual = away_y[cut:] - away_validation.predict(x[cut:])
    home_std = float(max(np.std(home_residual, ddof=1), 5.0))
    away_std = float(max(np.std(away_residual, ddof=1), 5.0))
    if np.std(home_residual) > 1e-9 and np.std(away_residual) > 1e-9:
        correlation = float(np.corrcoef(home_residual, away_residual)[0, 1])
        if not math.isfinite(correlation):
            correlation = 0.0
    else:
        correlation = 0.0
    correlation = float(np.clip(correlation, -0.8, 0.8))

    home_final = model().fit(x, home_y)
    away_final = model().fit(x, away_y)
    metrics = {
        "training_samples": int(cut),
        "validation_samples": int(n - cut),
        "home_score_mae": float(np.mean(np.abs(home_residual))),
        "away_score_mae": float(np.mean(np.abs(away_residual))),
        "home_score_rmse": float(np.sqrt(np.mean(home_residual ** 2))),
        "away_score_rmse": float(np.sqrt(np.mean(away_residual ** 2))),
        "residual_correlation": correlation,
    }
    paired_residuals = np.column_stack([home_residual, away_residual])
    return home_final, away_final, home_std, away_std, correlation, metrics, paired_residuals


def run_nba_prediction_from_history(
    snapshot_payload: dict[str, Any],
    historical_games: list[dict[str, Any]],
    *,
    database_path: str,
    min_training_rows: int = 150,
    model_version: str = "NBA-V10.2-SCORE-BASELINE",
    n_simulations: int = 200_000,
    min_edge: float = 0.025,
    min_ev: float = 0.02,
    raw_page_content: str | None = None,
    code_commit: str | None = None,
) -> dict[str, Any]:
    """Fit only completed games before tip-off, simulate both sides, and archive."""
    snapshot = validate_page_snapshot(snapshot_payload)
    if snapshot.sport != "nba":
        raise ValueError("NBA pipeline accepts NBA snapshots only")
    event_time = datetime.fromisoformat(snapshot.event_time.replace("Z", "+00:00"))
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=timezone.utc)
    pregame = [
        game for game in historical_games
        if final(game) and game_time(game) < event_time
    ]
    excluded = len(historical_games) - len(pregame)
    x_rows, home_y, away_y, dates, _ = make_examples(pregame)
    if len(x_rows) < min_training_rows:
        raise ValueError(
            f"only {len(x_rows)} usable pregame training rows; need {min_training_rows}"
        )
    x = np.asarray(x_rows, dtype=float)
    hy = np.asarray(home_y, dtype=float)
    ay = np.asarray(away_y, dtype=float)
    home_model, away_model, home_std, away_std, corr, fit_metrics, paired_residuals = _fit_score_models(x, hy, ay)
    live_x, feature_audit = build_live_features(
        historical_games, snapshot.home_team, snapshot.away_team, event_time
    )
    expected_home = float(home_model.predict(live_x)[0])
    expected_away = float(away_model.predict(live_x)[0])

    store = DatasetStore(database_path)
    store.save_snapshot(snapshot.to_dict(), raw_page_content)
    results = []
    for market in snapshot.markets:
        if market.market == "moneyline" and (market.home_odds is None or market.away_odds is None):
            results.append({"market": "moneyline", "status": "SKIPPED",
                            "reason": "both home and away moneyline odds are required"})
            continue
        if market.market == "spread" and (market.home_odds is None or market.away_odds is None):
            results.append({"market": "spread", "status": "SKIPPED",
                            "reason": "both home and away odds are required"})
            continue
        if market.market == "total" and (market.over_odds is None or market.under_odds is None):
            results.append({"market": "total", "status": "SKIPPED",
                            "reason": "both over and under odds are required"})
            continue

        sim = simulate_markets(
            snapshot.event_id, model_version, expected_home, expected_away,
            home_std, away_std,
            market.line if market.market == "spread" else 0.0,
            market.line if market.market == "total" else 0.0,
            correlation=corr, n_simulations=n_simulations, residual_pairs=paired_residuals,
        )
        if market.market == "moneyline":
            evaluation = evaluate_two_sides(
                "moneyline", "HOME", "AWAY",
                sim["home_win_probability"], sim["away_win_probability"],
                0.0, market.home_odds, market.away_odds,
                min_edge=min_edge, min_ev=min_ev,
            )
        elif market.market == "spread":
            evaluation = evaluate_two_sides(
                "spread", "HOME", "AWAY",
                sim["home_cover_probability"], sim["away_cover_probability"],
                sim["spread_push_probability"], market.home_odds, market.away_odds,
                min_edge=min_edge, min_ev=min_ev,
            )
        else:
            evaluation = evaluate_two_sides(
                "total", "OVER", "UNDER",
                sim["over_probability"], sim["under_probability"],
                sim["total_push_probability"], market.over_odds, market.under_odds,
                min_edge=min_edge, min_ev=min_ev,
            )

        # The available training labels are final scores only, not historical odds.
        # Preserve the model's diagnostic candidate, but block betting recommendations.
        candidate = evaluation["decision"]
        if candidate == "NO_BET":
            sides = evaluation.get("sides", [])
            if sides:
                candidate = max(
                    sides,
                    key=lambda side: (
                        side.get("conditional_probability", side.get("probability", 0.0)),
                        side.get("probability", 0.0),
                    ),
                )["selection"]
        selection = candidate
        chosen = next((s for s in evaluation["sides"] if s["selection"] == candidate), None)
        chosen_probability = chosen["probability"] if chosen else 0.0
        gate = evaluate_direction(probability=chosen_probability, decimal_odds=chosen["odds"] if chosen else None)
        direction_verified = market.direction_verified if market.market == "spread" else None
        reason = (
            "BASELINE_HOLD: score-only model has no historical spread/total odds labels "
            "or out-of-sample betting calibration; diagnostic candidate=" + candidate
        )
        if market.market == "spread" and not direction_verified:
            reason += "; PROVISIONAL_ONLY: spread side mapping has not been independently verified"
        prediction_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        prediction = {
            "prediction_id": prediction_id, "snapshot_id": snapshot.snapshot_id,
            "sport": "nba", "model_name": "NBA-V10-independent",
            "model_version": model_version, "code_commit": code_commit,
            "market": market.market, "selection": selection, "line": market.line,
            "direction_verified": direction_verified,
            "odds": chosen["odds"] if chosen else None,
            "model_probability": chosen["probability"] if chosen else None,
            "market_probability": chosen["fair_market_probability"] if chosen else None,
            "edge": chosen["edge"] if chosen else None,
            "expected_value": chosen["expected_value"] if chosen else None,
            "decision": "NO_BET", "recommendation_status": gate["status"], "recommendation_gate": gate, "decision_reason": reason,
            "simulation_runs": sim["simulation_count"], "random_seed": sim["random_seed"],
            "predicted_at": now, "home_team": snapshot.home_team,
            "away_team": snapshot.away_team, "simulation": sim,
            "two_sided_evaluation": evaluation, "diagnostic_candidate": candidate,
            "score_parameters": {
                "expected_home_score": expected_home, "expected_away_score": expected_away,
                "home_score_std": home_std, "away_score_std": away_std,
                "score_correlation": corr,
            },
            "market_source_label": market.source_label,
        }
        store.save_prediction(prediction)
        results.append({
            "market": market.market, "status": "DIRECTIONAL_LEAN_ONLY",
            "prediction_id": prediction_id, "selection": selection, "recommendation_status": gate["status"],
            "diagnostic_candidate": candidate, "direction_verified": direction_verified, "line": market.line,
            "simulation": sim, "evaluation": evaluation, "reason": reason,
        })


    # Always archive a score-derived winner direction, even when the page has no ML odds.
    moneyline_result = next((r for r in results if r.get("market") == "moneyline"
                             and r.get("status") in {"BASELINE_HOLD", "DIRECTIONAL_LEAN_ONLY"}), None)
    if moneyline_result is None:
        results = [r for r in results if not (r.get("market") == "moneyline"
                                               and r.get("status") == "SKIPPED")]
        winner_sim = simulate_markets(
            snapshot.event_id, model_version, expected_home, expected_away,
            home_std, away_std, 0.0, 0.0,
            correlation=corr, n_simulations=n_simulations, residual_pairs=paired_residuals,
        )
        winner_side = ("HOME" if winner_sim["home_win_probability"] >= winner_sim["away_win_probability"]
                       else "AWAY")
        winner_probability = winner_sim["home_win_probability"] if winner_side == "HOME" else winner_sim["away_win_probability"]
        winner_eval = {"decision": "NO_BET", "reason": "no moneyline odds supplied; diagnostic direction only",
            "sides": [
                {"selection": "HOME", "probability": winner_sim["home_win_probability"],
                 "conditional_probability": winner_sim["home_win_probability"], "odds": None,
                 "fair_market_probability": None, "edge": None, "expected_value": None},
                {"selection": "AWAY", "probability": winner_sim["away_win_probability"],
                 "conditional_probability": winner_sim["away_win_probability"], "odds": None,
                 "fair_market_probability": None, "edge": None, "expected_value": None},
            ]}
        winner_id = str(uuid.uuid4())
        winner_reason = "BASELINE_HOLD: no moneyline odds in page; score-derived winner direction only"
        store.save_prediction({
            "prediction_id": winner_id, "snapshot_id": snapshot.snapshot_id,
            "sport": "nba", "model_name": "NBA-V10-independent",
            "model_version": model_version, "code_commit": code_commit,
            "market": "moneyline", "selection": winner_side, "line": 0.0,
            "direction_verified": None, "odds": None, "model_probability": winner_probability,
            "market_probability": None, "edge": None, "expected_value": None,
            "decision": "NO_BET", "recommendation_status": "DIRECTIONAL_LEAN_ONLY", "decision_reason": winner_reason,
            "simulation_runs": winner_sim["simulation_count"], "random_seed": winner_sim["random_seed"],
            "predicted_at": datetime.now(timezone.utc).isoformat(),
            "home_team": snapshot.home_team, "away_team": snapshot.away_team,
            "simulation": winner_sim, "two_sided_evaluation": winner_eval,
            "diagnostic_candidate": winner_side, "score_parameters": {
                "expected_home_score": expected_home, "expected_away_score": expected_away,
                "home_score_std": home_std, "away_score_std": away_std, "score_correlation": corr},
            "market_source_label": "model-derived-no-moneyline-price",
        })
        results.append({"market": "moneyline", "status": "DIRECTIONAL_LEAN_ONLY",
            "prediction_id": winner_id, "selection": winner_side, "recommendation_status": "DIRECTIONAL_LEAN_ONLY",
            "diagnostic_candidate": winner_side, "diagnostic_probability": winner_probability,
            "direction_verified": None, "line": 0.0, "simulation": winner_sim,
            "evaluation": winner_eval, "reason": winner_reason})
        winner_prediction = {"selection": winner_side, "probability": winner_probability,
                             "status": "DIRECTIONAL_LEAN_ONLY_NO_MONEYLINE_ODDS"}
    else:
        winner_side = moneyline_result["diagnostic_candidate"]
        winner_probability = next((x["probability"] for x in moneyline_result["evaluation"]["sides"]
                                   if x["selection"] == winner_side), None)
        winner_prediction = {"selection": winner_side, "probability": winner_probability,
                             "status": "BASELINE_HOLD"}

    return {
        "sport": "nba", "event_id": snapshot.event_id,
        "snapshot_id": snapshot.snapshot_id, "model_version": model_version,
        "database": database_path, "results": results, "winner_prediction": winner_prediction,
        "historical_fit": {
            **fit_metrics, "usable_pregame_rows": len(x_rows),
            "first_training_event": dates[0], "last_training_event": dates[-1],
            "excluded_nonpregame_or_incomplete_games": excluded,
            **feature_audit,
        },
        "model_status": "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING",
        "archive_counts": store.dataset_counts(),
    }
