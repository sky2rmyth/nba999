"""End-to-end Football V11 snapshot -> recency-weighted history -> bivariate-Poisson simulation -> archive."""
from __future__ import annotations
from datetime import datetime,timezone
import uuid
from typing import Any
from .dataset_store import FootballDatasetStore
from .historical_import import load_history_games
from .bundled_history import load_bundled_history
from .consensus import aggregate_market_consensus
from .competition import model_route
from .decision import evaluate_1x2,evaluate_asian_handicap,evaluate_total,evaluate_two_way
from .v11_research import fit_time_weighted_strengths, dynamic_goal_rates
from .market_simulation import simulate_football_v11
from .page_snapshot import validate_page_snapshot
from .score_model import GoalParameters
from .recommendation_gate import evaluate_direction


def run_football_prediction(snapshot_payload: dict[str,Any],historical_games: list[dict[str,Any]]|None,
                            *,database_path: str,min_team_games: int=5,
                            model_version: str="FOOTBALL-V11-TIME-DECAY-BIVARIATE-POISSON",n_simulations: int=200_000,
                            min_edge: float=.02,min_ev: float=.01,
                            raw_page_content: str|None=None,code_commit: str|None=None):
    snap=validate_page_snapshot(snapshot_payload)
    classification=snap.competition_classification
    route=model_route(classification,season=snap.season,stage=snap.stage,leg=snap.leg)
    store=FootballDatasetStore(database_path)
    store.save_snapshot(snap.to_dict(),raw_page_content)
    if route["status"]=="HOLD":
        return {"sport":"football","event_id":snap.event_id,"snapshot_id":snap.snapshot_id,
                "competition":classification,"model_route":route,"status":"HOLD",
                "reason":"unknown competition; archived without generating a prediction",
                "results":[],"archive_counts":store.counts()}
    if historical_games is None:
        database_history=load_history_games(database_path,classification["competition_id"],snap.event_time)
        bundled_history=load_bundled_history(classification["competition_id"],snap.event_time)
        merged={g.get("event_id"):g for g in database_history}
        for game in bundled_history:
            merged.setdefault(game.get("event_id"),game)
        historical_games=list(merged.values())
    matching_history=[g for g in historical_games if g.get("competition_id")==classification["competition_id"]]
    if not matching_history:
        return {"sport":"football","event_id":snap.event_id,"snapshot_id":snap.snapshot_id,
                "competition":classification,"model_route":{"status":"HOLD","reason":"no historical rows for this exact competition_id"},
                "status":"HOLD","results":[],"archive_counts":store.counts()}
    fitted=fit_time_weighted_strengths(matching_history,snap.event_time,half_life_days=180.0,min_team_games=min_team_games)
    model_audit = {
        "model_family": "V11 180-day time-decayed attack-defence + bivariate Poisson simulation",
        "competition_id": classification["competition_id"],
        "historical_game_count": fitted["historical_game_count"],
        "excluded_future_games": fitted["excluded_future_games"],
        "as_of": fitted["as_of"],
        "teams_fitted": sorted(fitted["profiles"]),
        "min_team_games": min_team_games,
        "market_probability_calibration": "NOT_PROMOTED: requires chronological out-of-sample market-label calibration",
        "recency_half_life_days": 180.0,
        "simulation_family": "bivariate_poisson_shared_component_5pct",
    }
    if snap.home_team not in fitted["profiles"] or snap.away_team not in fitted["profiles"]:
        raise ValueError("home/away team missing from fitted pre-kickoff history")
    lambda_home,lambda_away=dynamic_goal_rates(snap.home_team,snap.away_team,fitted,
        shrinkage_games=8.0,home_advantage=1.0)
    params=GoalParameters(lambda_home,lambda_away,0.0,12,
        fitted["league_home_goals"],fitted["league_away_goals"])
    sim=simulate_football_v11(snap.event_id,model_version,lambda_home,lambda_away,
        n_simulations=n_simulations,shared_fraction=0.05,max_goals=12)
    results=[]
    for market in snap.markets:
        evaluation=None
        if market.market=="1x2":
            if None in (market.odds_home,market.odds_draw,market.odds_away):
                results.append({"market":"1x2","status":"SKIPPED","reason":"all three 1X2 odds required"}); continue
            evaluation=evaluate_1x2(sim,market.odds_home,market.odds_draw,market.odds_away,min_edge=min_edge,min_ev=min_ev)
        elif market.market=="total":
            if None in (market.odds_over,market.odds_under):
                results.append({"market":"total","status":"SKIPPED","reason":"both total odds required"}); continue
            evaluation=evaluate_total(sim,market.line,market.odds_over,market.odds_under,min_edge=min_edge,min_ev=min_ev)
        elif market.market=="asian_handicap":
            if None in (market.odds_home,market.odds_away):
                results.append({"market":"asian_handicap","status":"SKIPPED","reason":"both handicap odds required"}); continue
            evaluation=evaluate_asian_handicap(sim,market.line,market.odds_home,market.odds_away,min_edge=min_edge,min_ev=min_ev)
        elif market.market=="btts":
            if None in (market.odds_yes,market.odds_no):
                results.append({"market":"btts","status":"SKIPPED","reason":"both BTTS odds required"}); continue
            evaluation=evaluate_two_way(sim["btts_yes_probability"],sim["btts_no_probability"],
                market.odds_yes,market.odds_no,("YES","NO"),min_edge=min_edge,min_ev=min_ev)
        candidate=evaluation["decision"]
        if candidate == "NO_BET":
            sides=evaluation.get("sides",[])
            if sides:
                candidate=max(sides,key=lambda side:(
                    side.get("conditional_probability",side.get("probability",0.0)),
                    side.get("probability",0.0)) )["selection"]
        chosen=next((x for x in evaluation["sides"] if x["selection"]==candidate),None)
        # Goal-score history is not historical odds/market-label calibration.
        # Preserve the candidate for analysis, but suppress uncalibrated picks.
        selection=candidate
        gate=evaluate_direction(probability=chosen["probability"] if chosen else 0.0, decimal_odds=chosen["odds"] if chosen else None)
        direction_verified = market.direction_verified if market.market=="asian_handicap" else None
        hold_reason=("BASELINE_HOLD: football score model has no historical odds labels "
                     "or out-of-sample betting calibration; diagnostic candidate="+candidate)
        if market.market=="asian_handicap" and not direction_verified:
            hold_reason += "; PROVISIONAL_ONLY: handicap side mapping has not been independently verified"
        pred={"prediction_id":str(uuid.uuid4()),"snapshot_id":snap.snapshot_id,"sport":"football",
              "market":market.market,"selection":selection,"recommendation_status":gate["status"],"recommendation_gate":gate,"diagnostic_candidate":candidate,"direction_verified":direction_verified,
              "decision_reason":hold_reason,"line":market.line,
              "odds":chosen["odds"] if chosen else None,
              "model_probability":chosen["probability"] if chosen else None,
              "edge":chosen["edge"] if chosen else None,"expected_value":chosen["expected_value"] if chosen else None,
              "model_version":model_version,"model_audit":model_audit,"predicted_at":datetime.now(timezone.utc).isoformat(),
              "home_team":snap.home_team,"away_team":snap.away_team,"simulation":sim,
              "evaluation":evaluation,"score_parameters":{"home_lambda":params.home_lambda,
              "away_lambda":params.away_lambda,"rho":params.rho},
              "source_label":market.source_label,"timing":market.timing,"code_commit":code_commit}
        store.save_prediction(pred)
        results.append({"market":market.market,"status":"DIRECTIONAL_LEAN_ONLY","selection":pred["selection"],"recommendation_status":gate["status"],
                        "diagnostic_candidate":candidate,"direction_verified":direction_verified,"reason":hold_reason,
                        "prediction_id":pred["prediction_id"],"line":market.line,
                        "source_label":market.source_label,"source_company":market.source_company,
                        "period":market.period,"timing":market.timing,"evaluation":evaluation})

    # Always retain an explicit 1X2 direction even when the captured page has no usable 1X2 odds.
    one_x_two_result = next((r for r in results if r.get("market") == "1x2"
                             and r.get("status") in {"BASELINE_HOLD", "DIRECTIONAL_LEAN_ONLY"}), None)
    if one_x_two_result is None:
        results = [r for r in results if not (r.get("market") == "1x2"
                                               and r.get("status") == "SKIPPED")]
        winner_sides = [
            {"selection": "HOME", "probability": sim["home_win_probability"]},
            {"selection": "DRAW", "probability": sim["draw_probability"]},
            {"selection": "AWAY", "probability": sim["away_win_probability"]},
        ]
        winner_side = max(winner_sides, key=lambda side: side["probability"])["selection"]
        winner_probability = next(side["probability"] for side in winner_sides
                                  if side["selection"] == winner_side)
        winner_eval = {"decision": "NO_BET", "reason": "no usable 1X2 odds supplied; diagnostic direction only",
                       "sides": [dict(side, odds=None, fair_market_probability=None,
                                      edge=None, expected_value=None) for side in winner_sides]}
        winner_id = str(uuid.uuid4())
        winner_reason = "BASELINE_HOLD: no usable 1X2 odds in page; score-derived 1X2 direction only"
        winner_prediction_row = {
            "prediction_id": winner_id, "snapshot_id": snap.snapshot_id, "sport": "football",
            "market": "1x2", "selection": winner_side, "recommendation_status": "DIRECTIONAL_LEAN_ONLY", "diagnostic_candidate": winner_side,
            "direction_verified": None, "decision_reason": winner_reason, "line": 0.0,
            "odds": None, "model_probability": winner_probability, "edge": None,
            "expected_value": None, "model_version": model_version,
            "model_audit": model_audit,
            "predicted_at": datetime.now(timezone.utc).isoformat(),
            "home_team": snap.home_team, "away_team": snap.away_team,
            "simulation": sim, "evaluation": winner_eval,
            "score_parameters": {"home_lambda": params.home_lambda,
                                 "away_lambda": params.away_lambda, "rho": params.rho},
            "source_label": "model-derived-no-1x2-price", "timing": "diagnostic",
            "code_commit": code_commit,
        }
        store.save_prediction(winner_prediction_row)
        results.append({"market": "1x2", "status": "DIRECTIONAL_LEAN_ONLY", "selection": winner_side, "recommendation_status": "DIRECTIONAL_LEAN_ONLY",
                        "diagnostic_candidate": winner_side, "direction_verified": None,
                        "reason": winner_reason, "prediction_id": winner_id,
                        "evaluation": winner_eval})
        winner_prediction = {"selection": winner_side, "probability": winner_probability,
                             "status": "DIRECTIONAL_LEAN_ONLY_NO_1X2_ODDS"}
    else:
        winner_side = one_x_two_result["diagnostic_candidate"]
        winner_probability = next((side["probability"] for side in one_x_two_result["evaluation"]["sides"]
                                   if side["selection"] == winner_side), None)
        winner_prediction = {"selection": winner_side, "probability": winner_probability,
                             "status": "BASELINE_HOLD"}

    return {"sport":"football","event_id":snap.event_id,"snapshot_id":snap.snapshot_id,
            "model_version":model_version,"competition":classification,"model_route":route,"status":"DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING","historical_fit":{"game_count":fitted["historical_game_count"],
            "excluded_future_games":fitted["excluded_future_games"],"as_of":fitted["as_of"]},
            "simulation":sim,"cross_book_consensus":aggregate_market_consensus([m.__dict__ for m in snap.markets]),
            "results":results,"winner_prediction":winner_prediction,"archive_counts":store.counts()}
