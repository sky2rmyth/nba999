"""Expanding-window training and walk-forward evaluation for Football V10.

Date-only result sources are evaluated in strict date batches: all matches on a
calendar date share the same pre-date history, and results are appended only
once every forecast for that date has been produced.
"""
from __future__ import annotations
import csv, glob, hashlib, json, math
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from .history import fit_football_history
from .score_model import estimate_goal_parameters
from .market_simulation import score_matrix

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TEST_START = "2023-07-01T00:00:00+00:00"
MODEL_VERSION = "FOOTBALL-V10.2-CC0-EXPANDING"
SPORT_NAME = "football"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_results():
    rows, seen = [], set()
    for path in sorted(glob.glob(str(DATA_DIR / "openfootball-results-*.csv"))):
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("source_id") != "openfootball_football_json_cc0":
                    continue
                if r.get("competition_id") not in {"ENG_PL","GER_BUNDESLIGA","ESP_LALIGA","ITA_SERIE_A","FRA_LIGUE_1"}:
                    continue
                if not r.get("home_score") or not r.get("away_score"):
                    continue
                if r["event_id"] in seen:
                    continue
                seen.add(r["event_id"])
                r["home_score"], r["away_score"] = int(r["home_score"]), int(r["away_score"])
                r["sport"] = "football"
                rows.append(r)
    return sorted(rows, key=lambda x: (x["event_time"], x["competition_id"], x["event_id"]))


def probabilities(matrix):
    n = matrix.shape[0]
    home = sum(matrix[i,j] for i in range(n) for j in range(n) if i > j)
    draw = sum(matrix[i,i] for i in range(n))
    away = sum(matrix[i,j] for i in range(n) for j in range(n) if i < j)
    over = sum(matrix[i,j] for i in range(n) for j in range(n) if i+j > 2.5)
    btts = sum(matrix[i,j] for i in range(1,n) for j in range(1,n))
    return [float(home),float(draw),float(away)],float(over),float(1-over),float(btts)


def score_bucket(records):
    if not records:
        return {"n":0,"hit_rate":None,"brier":None,"log_loss":None}
    n = len(records)
    return {"n":n,"hit_rate":sum(x["hit"] for x in records)/n,
            "brier":sum(x["brier"] for x in records)/n,
            "log_loss":sum(x["log_loss"] for x in records)/n}


def metric_record(probs, actual, multiclass=False):
    if multiclass:
        p = [max(min(x,1-1e-15),1e-15) for x in probs]
        return {"hit":int(max(range(len(p)),key=lambda i:p[i])==actual),
                "brier":sum((p[i]-int(i==actual))**2 for i in range(len(p))),
                "log_loss":-math.log(p[actual])}
    p = max(min(float(probs),1-1e-15),1e-15)
    return {"hit":int((p>=.5)==bool(actual)),
            "brier":(p-float(actual))**2,
            "log_loss":-math.log(p if actual else 1-p)}


def external_market_benchmark():
    path = DATA_DIR / "tipsaudit-1x2-public-ccby.csv"
    if not path.exists():
        return {"n":0,"note":"TipsAudit dataset unavailable"}
    records = []
    with path.open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("void_reason") or r.get("result") not in {"1","X","2"}:
                continue
            if r.get("teams_reversed_after_logging") == "1":
                continue
            try:
                p = [float(r["fair_prob_home"]),float(r["fair_prob_draw"]),float(r["fair_prob_away"])]
                if any(x<=0 or x>=1 for x in p) or abs(sum(p)-1)>.005:
                    continue
                actual = {"1":0,"X":1,"2":2}[r["result"]]
                records.append(metric_record(p,actual,multiclass=True))
            except (KeyError,ValueError):
                continue
    result = score_bucket(records)
    result["note"] = "Separate external market-probability benchmark; not the V10 model and not same-period paired evaluation"
    return result




def load_settlement_ledger():
    """Summarize verified postgame outcomes; never leak them into pregame score features."""
    path = DATA_DIR / "history" / "settlement-ledger.jsonl"
    rows, malformed = [], 0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row.get("sport") == SPORT_NAME and row.get("source_url") and row.get("verified_at"):
                    rows.append(row)
            except json.JSONDecodeError:
                malformed += 1
    return {
        "file": path.name,
        "event_count": len(rows),
        "unique_prediction_count": len({r.get("prediction_id") for r in rows}),
        "market_counts": {m: sum(r.get("market") == m for r in rows)
                          for m in sorted({r.get("market") for r in rows if r.get("market")})},
        "status_counts": {s: sum(r.get("status") == s for r in rows)
                          for s in sorted({r.get("status") for r in rows if r.get("status")})},
        "probability_observation_count": sum(r.get("probability") is not None or r.get("probability_components") is not None for r in rows),
        "production_calibration_eligible_count": sum(r.get("production_calibration_eligible") is True for r in rows),
        "diagnostic_only_count": sum(r.get("production_calibration_eligible") is not True for r in rows),
        "malformed_lines": malformed,
        "usage": "Verified outcomes are available for postgame evaluation; only explicitly production-calibrated probabilities may fit betting calibrators. Never use result fields as pregame features."
    }


def load_analysis_feedback_pool():
    """Ingest recovered match analyses for audit and future market calibration."""
    paths = sorted((DATA_DIR / "training").glob("analysis-feedback-*.jsonl"))
    rows, malformed = [], 0
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    malformed += 1
    unique = {}
    for row in rows:
        key = (row.get("sport"), row.get("match_id"))
        if key not in unique:
            unique[key] = row
    records = list(unique.values())
    return {
        "files": [p.name for p in paths],
        "record_count": len(records),
        "result_known_count": sum(r.get("label_status") == "result_known" for r in records),
        "production_calibration_eligible_count": sum(r.get("production_model_fit_eligible") is True for r in records),
        "malformed_lines": malformed,
        "settlement_ledger": load_settlement_ledger(),
        "policy": "Feedback records are retained for audit and future market calibration; uncalibrated/manual probabilities are not used to fit production probabilities.",
    }



def load_error_analysis_pool():
    """Load every dated audit file for this sport; audits are diagnostics, never pregame features."""
    import glob
    paths = sorted(glob.glob(str(DATA_DIR / "training" / "error-analysis-*.jsonl")))
    rows, malformed = [], 0
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if row.get("sport") == SPORT_NAME:
                        rows.append(row)
                except json.JSONDecodeError:
                    malformed += 1
    unique = {}
    for row in rows:
        key = (row.get("date"), row.get("event"), row.get("market"), row.get("pick"))
        unique[key] = row
    records = list(unique.values())
    return {
        "files": [Path(p).name for p in paths],
        "record_count": len(records),
        "market_counts": {market: sum(r.get("market") == market for r in records)
                          for market in sorted({r.get("market") for r in records if r.get("market")})},
        "root_cause_confirmed_count": sum(r.get("root_cause") not in (None, "undetermined") for r in records),
        "control_sample_count": sum(r.get("audit_classification") == "recorded_pick_won_on_recovered_result" for r in records),
        "malformed_lines": malformed,
        "usage": "postgame diagnostic and future model-improvement evidence only; never a pregame feature or direct score-model label"
    }


def run_training():
    rows = load_results()
    if not rows:
        raise RuntimeError("No OpenFootball result rows found")
    by_comp = defaultdict(list)
    for r in rows:
        by_comp[r["competition_id"]].append(r)
    per_comp = {}
    all_model = {"1x2":[],"total":[],"btts":[]}
    all_base = {"1x2":[],"total":[],"btts":[]}
    for comp,games in sorted(by_comp.items()):
        games.sort(key=lambda x:x["event_time"])
        test = [g for g in games if g["event_time"]>=TEST_START]
        hist = []
        model = {"1x2":[],"total":[],"btts":[]}
        base = {"1x2":[],"total":[],"btts":[]}
        skipped = 0
        grouped_by_day = defaultdict(list)
        for game in games:
            grouped_by_day[game["event_time"][:10]].append(game)
        for day in sorted(grouped_by_day):
            day_games = grouped_by_day[day]
            # Date-only source timestamps: every match on this date is predicted
            # from history strictly before the date. No same-day result is visible.
            pre = list(hist)
            day_predictions = []
            for game in day_games:
                if game["event_time"] < TEST_START:
                    continue
                try:
                    fitted = fit_football_history(pre, game["event_time"], min_team_games=5)
                    if game["home_team"] not in fitted["profiles"] or game["away_team"] not in fitted["profiles"]:
                        raise ValueError("team profile not ready")
                    params = estimate_goal_parameters(
                        fitted["profiles"][game["home_team"]], fitted["profiles"][game["away_team"]],
                        league_home_goals=fitted["league_home_goals"],
                        league_away_goals=fitted["league_away_goals"], home_advantage=1.0)
                    p1x2, p_over, p_under, p_btts = probabilities(score_matrix(params))
                    actual_1x2 = 0 if game["home_score"] > game["away_score"] else 1 if game["home_score"] == game["away_score"] else 2
                    actual_total = int(game["home_score"] + game["away_score"] > 2.5)
                    actual_btts = int(game["home_score"] > 0 and game["away_score"] > 0)
                    day_predictions.append((game, p1x2, p_over, p_btts, actual_1x2, actual_total, actual_btts))
                except (ValueError, KeyError):
                    skipped += 1
            # Score and baseline labels are evaluated only after all same-day
            # forecasts have been produced from the identical pre-day history.
            n = len(pre)
            if n:
                bh = sum(x["home_score"] > x["away_score"] for x in pre) / n
                bd = sum(x["home_score"] == x["away_score"] for x in pre) / n
                ba = 1 - bh - bd
                bo = sum(x["home_score"] + x["away_score"] > 2.5 for x in pre) / n
                bb = sum(x["home_score"] > 0 and x["away_score"] > 0 for x in pre) / n
            for game, p1x2, p_over, p_btts, actual_1x2, actual_total, actual_btts in day_predictions:
                model["1x2"].append(metric_record(p1x2, actual_1x2, multiclass=True))
                model["total"].append(metric_record(p_over, actual_total))
                model["btts"].append(metric_record(p_btts, actual_btts))
                if n:
                    base["1x2"].append(metric_record([bh, bd, ba], actual_1x2, multiclass=True))
                    base["total"].append(metric_record(bo, actual_total))
                    base["btts"].append(metric_record(bb, actual_btts))
            # Only now expose all results from this date to later dates.
            hist.extend(day_games)
        per_comp[comp] = {
            "historical_rows":len(games),"test_rows":len(test),"skipped_test_rows":skipped,
            "model":{"1x2":score_bucket(model["1x2"]),"over_under_2_5":score_bucket(model["total"]),"btts":score_bucket(model["btts"])},
            "pre_match_frequency_baseline":{"1x2":score_bucket(base["1x2"]),"over_under_2_5":score_bucket(base["total"]),"btts":score_bucket(base["btts"])}}
        for key in all_model:
            all_model[key].extend(model[key])
            all_base[key].extend(base[key])
    artifacts = {}
    for comp,games in sorted(by_comp.items()):
        last = datetime.fromisoformat(games[-1]["event_time"].replace("Z","+00:00"))+timedelta(days=1)
        fitted = fit_football_history(games,last.isoformat(),min_team_games=5)
        artifacts[comp] = {"league_home_goals":fitted["league_home_goals"],
            "league_away_goals":fitted["league_away_goals"],
            "training_match_count":fitted["historical_game_count"],"as_of":fitted["as_of"],
            "teams":{name:profile.__dict__ for name,profile in fitted["profiles"].items()}}
    source_files = sorted(Path(DATA_DIR).glob("openfootball-results-*.csv"))
    digest = hashlib.sha256()
    for p in source_files:
        digest.update(p.read_bytes())
    report = {
        "model_version":MODEL_VERSION,"trained_at":datetime.now(timezone.utc).isoformat(),
        "data_source":"OpenFootball football.json, CC0 public domain",
        "data_sha256":digest.hexdigest(),"source_files":[p.name for p in source_files],
        "total_matches":len(rows),
        "analysis_feedback_pool":load_analysis_feedback_pool(),
             "error_analysis_pool":load_error_analysis_pool(),"competitions":sorted(by_comp),
        "train_test_protocol":"expanding chronological walk-forward; test from 2023-07-01; same-day games excluded from history",
        "date_precision":"source provides calendar date; 00:00 UTC is a date marker, not asserted kickoff time",
        "overall":{"model":{"1x2":score_bucket(all_model["1x2"]),"over_under_2_5":score_bucket(all_model["total"]),"btts":score_bucket(all_model["btts"])},
            "pre_match_frequency_baseline":{"1x2":score_bucket(all_base["1x2"]),"over_under_2_5":score_bucket(all_base["total"]),"btts":score_bucket(all_base["btts"])},
            "external_tipsaudit_market_benchmark":external_market_benchmark()},
        "per_competition":per_comp,
        "market_coverage":{"1x2":"score-derived probabilities evaluated on results",
            "over_under_2_5":"FIXED 2.5-GOAL REFERENCE THRESHOLD ONLY; NOT a captured match market line and NOT a betting-market validation",
            "btts":"score-derived probabilities evaluated on results",
            "asian_handicap":"NOT_VALIDATED: no historical handicap lines in this dataset",
            "odds_ev_roi_clv":"NOT_VALIDATED: no historical bookmaker odds in this dataset"}}
    (DATA_DIR/"trained-model-v10.2.json").write_text(json.dumps({"metadata":report,"competition_models":artifacts},ensure_ascii=False,indent=2),encoding="utf-8")
    (DATA_DIR/"training-report-v10.2.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__ == "__main__":
    run_training()
