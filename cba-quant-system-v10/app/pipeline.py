"""End-to-end CBA page snapshot -> score baseline -> Monte Carlo -> two-sided EV -> archive.

The caller must supply independently sourced CBA team profiles and league baselines.
This module never guesses missing team statistics or handicap direction.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
import uuid
from typing import Any

from .decision import evaluate_spread, evaluate_total
from .recommendation_gate import evaluate_direction
from .dataset_store import DatasetStore
from .market_simulation import simulate_markets
from .page_snapshot import validate_page_snapshot
from .score_model import TeamProfile, ScoreParameters, estimate_score_parameters


def run_cba_prediction(
    snapshot_payload: dict[str, Any],
    team_profiles: dict[str, TeamProfile],
    *,
    league_pace: float | None,
    league_offensive_rating: float | None,
    home_court_points: float | None,
    database_path: str,
    model_version: str = "CBA-V10.1",
    n_simulations: int = 200_000,
    min_edge: float = 0.02,
    min_ev: float = 0.01,
    raw_page_content: str | None = None,
    code_commit: str | None = None,
    trained_score_parameters: ScoreParameters | None = None,
    model_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run and persist one CBA event snapshot.

    Spread market line contract: line is normalized home_spread (negative means
    home gives points; positive means away gives points). The page extractor must
    set direction_verified=true only after checking team names, market labels,
    favorite identity and corroborating page data.
    """
    snapshot = validate_page_snapshot(snapshot_payload)
    if trained_score_parameters is None:
        if snapshot.home_team not in team_profiles or snapshot.away_team not in team_profiles:
            raise ValueError("missing CBA TeamProfile; refusing to invent team statistics")
        if league_pace is None or league_offensive_rating is None or home_court_points is None:
            raise ValueError("league pace, offensive rating and home-court points are required for the CBA baseline")
        params = estimate_score_parameters(
            team_profiles[snapshot.home_team], team_profiles[snapshot.away_team],
            league_pace, league_offensive_rating, home_court_points,
        )
    else:
        params = trained_score_parameters
    store = DatasetStore(database_path)
    store.save_snapshot(snapshot.to_dict(), raw_page_content)

    results: list[dict[str, Any]] = []
    for index, market in enumerate(snapshot.markets):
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
            snapshot.event_id, model_version, params,
            market.line if market.market == "spread" else 0.0,
            market.line if market.market == "total" else 0.0,
            n_simulations=n_simulations,
        )
        if market.market == "moneyline":
            evaluation = evaluate_spread(
                {"home_cover_probability": sim["home_win_probability"],
                 "away_cover_probability": sim["away_win_probability"],
                 "spread_push_probability": 0.0},
                market.home_odds, market.away_odds,
                min_edge=min_edge, min_ev=min_ev)
            for side in evaluation["sides"]:
                side["selection"] = {"A": "HOME", "B": "AWAY"}.get(side["selection"], side["selection"])
            if evaluation["decision"] in {"A", "B"}:
                evaluation["decision"] = {"A": "HOME", "B": "AWAY"}[evaluation["decision"]]
        elif market.market == "spread":
            evaluation = evaluate_spread(sim, market.home_odds, market.away_odds,
                                         min_edge=min_edge, min_ev=min_ev)
            side_map = {"A": "HOME", "B": "AWAY"}
        else:
            evaluation = evaluate_total(sim, market.over_odds, market.under_odds,
                                        min_edge=min_edge, min_ev=min_ev)
            side_map = {"A": "OVER", "B": "UNDER"}

        if market.market == "spread":
            side_map = {"A": "HOME", "B": "AWAY"}
        elif market.market == "total":
            side_map = {"A": "OVER", "B": "UNDER"}
        else:
            side_map = {}
        for side in evaluation.get("sides", []):
            side["selection"] = side_map.get(side["selection"], side["selection"])
        evaluation["decision"] = side_map.get(evaluation["decision"], evaluation["decision"])
        selected_key = evaluation["decision"]
        if selected_key == "NO_BET":
            sides = evaluation.get("sides", [])
            if sides:
                selected_key = max(
                    sides,
                    key=lambda side: (
                        side.get("conditional_probability", side.get("probability", 0.0)),
                        side.get("probability", 0.0),
                    ),
                )["selection"]
        candidate = next((s for s in evaluation["sides"] if s["selection"] == selected_key), None)
        # Historical CBA odds/market labels are not yet available for calibration.
        # Archive the score-baseline candidate, but do not issue a betting pick.
        selection = selected_key
        selected = candidate
        gate = evaluate_direction(probability=selected["probability"] if selected else 0.0, decimal_odds=selected["odds"] if selected else None)
        direction_verified = market.direction_verified if market.market == "spread" else None
        decision_reason = (
            "BASELINE_HOLD: CBA score baseline has no historical spread/total odds labels "
            "or out-of-sample betting calibration; diagnostic candidate=" + selected_key
        )
        if market.market == "spread" and not direction_verified:
            decision_reason += "; PROVISIONAL_ONLY: spread side mapping has not been independently verified"
        prediction_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        prediction = {
            "prediction_id": prediction_id,
            "snapshot_id": snapshot.snapshot_id,
            "sport": "cba",
            "model_name": "CBA-V11-independent" if model_version.startswith("CBA-V11") else "CBA-V10-independent",
            "model_version": model_version,
            "code_commit": code_commit,
            "market": market.market,
            "direction_verified": direction_verified,
            "selection": selection,
            "line": market.line,
            "odds": selected["odds"] if selected else None,
            "model_probability": selected["probability"] if selected else None,
            "market_probability": selected["fair_market_probability"] if selected else None,
            "edge": selected["edge"] if selected else None,
            "expected_value": selected["expected_value"] if selected else None,
            "decision": "NO_BET",
            "recommendation_status": gate["status"], "recommendation_gate": gate,
            "decision_reason": decision_reason,
            "diagnostic_candidate": selected_key,
            "simulation_runs": sim["simulation_count"],
            "random_seed": sim["random_seed"],
            "predicted_at": now,
            "home_team": snapshot.home_team,
            "away_team": snapshot.away_team,
            "simulation": sim,
            "two_sided_evaluation": evaluation,
            "score_parameters": {
                "expected_home_score": params.expected_home_score,
                "expected_away_score": params.expected_away_score,
                "home_score_std": params.home_score_std,
                "away_score_std": params.away_score_std,
                "score_correlation": params.score_correlation,
                "projected_pace": params.projected_pace,
            },
            "market_source_label": market.source_label,
            "market_timing": market.timing,
            "model_audit": model_audit or {},
        }
        store.save_prediction(prediction)
        results.append({"market": market.market, "status": "DIRECTIONAL_LEAN_ONLY",
                        "prediction_id": prediction_id, "selection": selection, "recommendation_status": gate["status"],
                        "diagnostic_candidate": selected_key, "direction_verified": direction_verified, "reason": decision_reason,
                        "line": market.line, "simulation": sim,
                        "evaluation": evaluation})


    # Always archive a score-derived winner direction when no ML market was captured.
    moneyline_result = next((r for r in results if r.get("market") == "moneyline"
                             and r.get("status") in {"BASELINE_HOLD", "DIRECTIONAL_LEAN_ONLY"}), None)
    if moneyline_result is None:
        results = [r for r in results if not (r.get("market") == "moneyline"
                                               and r.get("status") == "SKIPPED")]
        winner_sim = simulate_markets(snapshot.event_id, model_version, params, 0.0, 0.0,
                                      n_simulations=n_simulations)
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
            "sport": "cba", "model_name": "CBA-V11-independent" if model_version.startswith("CBA-V11") else "CBA-V10-independent",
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
                "expected_home_score": params.expected_home_score,
                "expected_away_score": params.expected_away_score,
                "home_score_std": params.home_score_std,
                "away_score_std": params.away_score_std,
                "score_correlation": params.score_correlation,
                "projected_pace": params.projected_pace},
            "market_source_label": "model-derived-no-moneyline-price",
            "model_audit": model_audit or {},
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
        "sport": "cba", "event_id": snapshot.event_id,
        "snapshot_id": snapshot.snapshot_id, "model_version": model_version,
        "database": database_path, "results": results, "winner_prediction": winner_prediction,
        "model_status": "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING",
        "archive_counts": store.dataset_counts(),
    }


def run_cba_prediction_from_history(
    snapshot_payload: dict[str, Any],
    historical_games: list[dict[str, Any]],
    *,
    database_path: str,
    min_team_games: int = 5,
    model_version: str = "CBA-V10.1",
    n_simulations: int = 200_000,
    min_edge: float = 0.02,
    min_ev: float = 0.01,
    raw_page_content: str | None = None,
    code_commit: str | None = None,
) -> dict[str, Any]:
    """Fit only pre-event CBA history, then execute the same persisted pipeline."""
    from .history import fit_cba_history

    snapshot = validate_page_snapshot(snapshot_payload)
    fitted = fit_cba_history(
        historical_games, snapshot.event_time, min_team_games=min_team_games
    )
    result = run_cba_prediction(
        snapshot_payload, fitted["profiles"],
        league_pace=fitted["league_pace"],
        league_offensive_rating=fitted["league_offensive_rating"],
        home_court_points=fitted["home_court_points"],
        database_path=database_path, model_version=model_version,
        n_simulations=n_simulations, min_edge=min_edge, min_ev=min_ev,
        raw_page_content=raw_page_content, code_commit=code_commit,
    )
    result["historical_fit"] = {
        "historical_game_count": fitted["historical_game_count"],
        "excluded_future_games": fitted["excluded_future_games"],
        "as_of": fitted["as_of"],
        "teams_fitted": sorted(fitted["profiles"]),
        "min_team_games": min_team_games,
    }
    return result


def run_cba_prediction_from_trained_model(
    snapshot_payload: dict[str, Any],
    historical_games: list[dict[str, Any]],
    *, database_path: str, model_dir: str | None = None,
    model_version: str = "CBA-SCORE-V1-TRAINED", n_simulations: int = 200_000,
    min_edge: float = 0.02, min_ev: float = 0.01,
    raw_page_content: str | None = None, code_commit: str | None = None,
) -> dict[str, Any]:
    """Run the deployable CBA score model trained by app.train_history.

    The model must be a CBA artifact. Live features use only completed games
    strictly before tip-off; uncertainty comes from its chronological holdout.
    """
    from .train_history import build_live_features

    snapshot = validate_page_snapshot(snapshot_payload)
    if snapshot.sport != "cba":
        raise ValueError("CBA trained pipeline accepts CBA snapshots only")
    root = Path(model_dir) if model_dir else Path(__file__).resolve().parents[1] / "models"
    model_path, metrics_path = root / "score_model.joblib", root / "training_metrics.json"
    if not model_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("trained CBA score model or training_metrics.json is missing; run CBA Historical Training first")
    bundle = joblib.load(model_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if bundle.get("sport") != "cba" or metrics.get("sport") != "cba":
        raise ValueError("refusing to load a non-CBA trained model into the CBA pipeline")
    live_x, feature_audit = build_live_features(
        historical_games, snapshot.home_team, snapshot.away_team, snapshot.event_time
    )
    expected_home = float(bundle["home_score_model"].predict(live_x)[0])
    expected_away = float(bundle["away_score_model"].predict(live_x)[0])
    holdout = metrics.get("final_holdout", {})
    home_metrics, away_metrics = holdout.get("home_score", {}), holdout.get("away_score", {})
    home_std = float(home_metrics.get("residual_std") or home_metrics.get("rmse") or 10.5)
    away_std = float(away_metrics.get("residual_std") or away_metrics.get("rmse") or 10.5)
    correlation = float(holdout.get("residual_correlation", 0.0))
    params = ScoreParameters(expected_home, expected_away, home_std, away_std,
                             max(-0.8, min(0.8, correlation)), 0.0)
    result = run_cba_prediction(
        snapshot_payload, {}, league_pace=93.0, league_offensive_rating=108.0,
        home_court_points=0.0, database_path=database_path,
        model_version=model_version, n_simulations=n_simulations,
        min_edge=min_edge, min_ev=min_ev, raw_page_content=raw_page_content,
        code_commit=code_commit, trained_score_parameters=params,
    )
    result["model_status"] = "DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING"
    result["trained_model_audit"] = {
        "model_version": bundle.get("model_version"),
        "training_samples": bundle.get("training_samples"),
        "first_event": bundle.get("first_event"), "last_event": bundle.get("last_event"),
        "holdout": holdout, "feature_audit": feature_audit,
        "probability_calibration": "NOT_AVAILABLE: historical market odds labels are absent",
    }
    return result



def run_cba_prediction_from_history_v11(
    snapshot_payload: dict[str, Any],
    historical_games: list[dict[str, Any]],
    *,
    database_path: str,
    min_training_rows: int = 150,
    model_version: str = "CBA-V11-RIDGE-ELO-EXPERIMENTAL",
    n_simulations: int = 200_000,
    min_edge: float = 0.02,
    min_ev: float = 0.01,
    raw_page_content: str | None = None,
    code_commit: str | None = None,
) -> dict[str, Any]:
    """V11 CBA score-only candidate: standardized Ridge + Elo, isolated from NBA."""
    from .train_history import final, game_time
    from .v11_research import (
        build_pregame_score_examples, build_live_score_features,
        fit_v11_ridge_score_models,
    )
    snapshot = validate_page_snapshot(snapshot_payload)
    if snapshot.sport != "cba":
        raise ValueError("CBA V11 history pipeline accepts CBA snapshots only")
    event_time = datetime.fromisoformat(snapshot.event_time.replace("Z", "+00:00"))
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=timezone.utc)
    pregame = []
    for game in historical_games:
        if not final(game):
            continue
        when = game_time(game)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if when < event_time:
            pregame.append(game)
    x_rows, home_y, away_y, dates = build_pregame_score_examples(pregame, include_elo=True)
    if len(x_rows) < min_training_rows:
        raise ValueError(f"only {len(x_rows)} leakage-safe CBA V11 rows; need {min_training_rows}")
    x = np.asarray(x_rows, dtype=float)
    home_model, away_model, home_std, away_std, corr, fit_metrics, paired_residuals = (
        fit_v11_ridge_score_models(x, home_y, away_y, alpha=12.0)
    )
    live_x, feature_audit = build_live_score_features(
        historical_games, snapshot.home_team, snapshot.away_team,
        event_time.isoformat(), home_advantage=55.0,
    )
    params = ScoreParameters(
        expected_home_score=float(home_model.predict(live_x)[0]),
        expected_away_score=float(away_model.predict(live_x)[0]),
        home_score_std=home_std, away_score_std=away_std,
        score_correlation=corr, projected_pace=0.0,
    )
    result = run_cba_prediction(
        snapshot_payload, {}, league_pace=None, league_offensive_rating=None,
        home_court_points=None, database_path=database_path,
        model_version=model_version, n_simulations=n_simulations,
        min_edge=min_edge, min_ev=min_ev, raw_page_content=raw_page_content,
        code_commit=code_commit, trained_score_parameters=params,
        model_audit={"fit_metrics": fit_metrics, "feature_audit": feature_audit,
                     "training_rows": int(len(x)), "feature_count": int(x.shape[1]),
                     "feature_contract": "17 rolling score features + home Elo + away Elo + Elo home-win probability",
                     "pace_note": "No possessions source used; direct score regression."},
    )
    result["model_fit_metrics"] = fit_metrics
    result["feature_audit"] = feature_audit
    result["training_rows"] = int(len(x))
    result["feature_contract"] = "17 rolling score features + home Elo + away Elo + Elo home-win probability"
    result["pace_note"] = "No possessions source used; V11 score regression predicts points directly."
    return result
