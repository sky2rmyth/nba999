"""Chronological score-only training from completed BALLDONTLIE games."""
from __future__ import annotations
import argparse, json, math, os, time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib, numpy as np, requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPORT_NAME = "cba"
FEATURES = ["home_pf5","home_pa5","home_pf10","home_pa10","home_win10","home_rest","home_games",
            "away_pf5","away_pa5","away_pf10","away_pa10","away_win10","away_rest","away_games",
            "form_pf_diff5","form_pa_diff5","form_win_diff10"]
API = {"nba":"https://api.balldontlie.io/nba/v1/games","cba":"https://api.balldontlie.io/cba/v1/games"}

def game_time(g):
    v=g.get("datetime") or g.get("date")
    if not v: raise ValueError(f"game {g.get('id')} has no date")
    if len(v)==10: v += "T00:00:00+00:00"
    return datetime.fromisoformat(v.replace("Z","+00:00"))

def final(g):
    return str(g.get("status","")).strip().lower() in {"final","completed","complete","finished"} and g.get("home_team_score") is not None and g.get("visitor_team_score") is not None

def team_name(t):
    if isinstance(t,dict): return str(t.get("full_name") or t.get("name") or t.get("abbreviation") or t.get("id"))
    return str(t)

def fetch_games(sport, first, last, delay):
    key=(os.getenv("BALLDONTLIE_CBA_API_KEY") if sport=="cba" else None) or os.getenv("BALLDONTLIE_API_KEY")
    if not key: raise RuntimeError("Missing BALLDONTLIE_API_KEY (or BALLDONTLIE_CBA_API_KEY)")
    s=requests.Session(); s.headers.update({"Authorization":key})
    games={}
    for season in range(first,last+1):
        cursor=None
        while True:
            params=[("per_page",100),("seasons[]",season)]
            if cursor is not None: params.append(("cursor",cursor))
            r=None
            for attempt in range(8):
                candidate=s.get(API[sport],params=params,timeout=45)
                if candidate.status_code == 429:
                    retry_after=candidate.headers.get("Retry-After")
                    wait=float(retry_after) if retry_after and retry_after.replace(".","",1).isdigit() else max(delay, 15.0*(attempt+1))
                    print(f"Rate limited on {sport.upper()} season {season}; waiting {wait:.1f}s")
                    time.sleep(wait)
                    continue
                r=candidate
                break
            if r is None:
                raise RuntimeError(f"{sport.upper()} API remained rate-limited after 8 retries")
            if r.status_code in (401,403):
                raise RuntimeError(f"{sport.upper()} API access denied (HTTP {r.status_code}); check key/league plan")
            r.raise_for_status(); data=r.json()
            for g in data.get("data",[]):
                if final(g): games[str(g["id"])]=g
            cursor=(data.get("meta") or {}).get("next_cursor")
            time.sleep(max(0,delay))
            if not cursor: break
        print(f"{sport.upper()} season {season}: unique completed games={len(games)}")
    return sorted(games.values(),key=game_time)


def load_cached_games(path, sport):
    """Rehydrate the previously verified completed-game cache for fast retraining."""
    cached = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            home = row.get("home_team")
            away = row.get("away_team") or row.get("visitor_team")
            date = row.get("datetime") or row.get("date")
            if not home or not away or not date:
                continue
            cached.append({
                "id": row.get("game_id", row.get("id")),
                "datetime": date,
                "status": "Final",
                "home_team": home,
                "visitor_team": away,
                "home_team_score": row.get("home_score", row.get("home_team_score")),
                "visitor_team_score": row.get("away_score", row.get("visitor_team_score")),
                "season": row.get("season"),
                "season_type": row.get("season_type"),
            })
    return sorted([g for g in cached if final(g)], key=game_time)


def make_examples(games):
    hist=defaultdict(lambda:deque(maxlen=10)); last={}
    X=[]; yh=[]; ya=[]; dates=[]; rows=[]
    def form(team,when):
        h=list(hist[team])
        if len(h)<5:return None
        a=h[-5:]; b=h[-10:]
        rest=(when.date()-last[team].date()).days if team in last else 7
        return {"pf5":float(np.mean([x["pf"] for x in a])),"pa5":float(np.mean([x["pa"] for x in a])),
                "pf10":float(np.mean([x["pf"] for x in b])),"pa10":float(np.mean([x["pa"] for x in b])),
                "win10":float(np.mean([x["win"] for x in b])),"rest":float(min(max(rest,0),7)),"games":float(len(h))}
    for g in sorted(games,key=game_time):
        dt=game_time(g); home=team_name(g.get("home_team")); away=team_name(g.get("visitor_team"))
        if not home or not away or home==away: continue
        hs=float(g["home_team_score"]); aws=float(g["visitor_team_score"])
        hf=form(home,dt); af=form(away,dt)
        if hf and af:
            X.append([hf["pf5"],hf["pa5"],hf["pf10"],hf["pa10"],hf["win10"],hf["rest"],hf["games"],
                      af["pf5"],af["pa5"],af["pf10"],af["pa10"],af["win10"],af["rest"],af["games"],
                      hf["pf5"]-af["pf5"],hf["pa5"]-af["pa5"],hf["win10"]-af["win10"]])
            yh.append(hs); ya.append(aws); dates.append(dt.isoformat())
            rows.append({"game_id":g.get("id"),"date":dt.isoformat(),"home_team":home,"away_team":away,
                         "home_score":hs,"away_score":aws,"season":g.get("season"),"season_type":g.get("season_type")})
        hist[home].append({"pf":hs,"pa":aws,"win":float(hs>aws)})
        hist[away].append({"pf":aws,"pa":hs,"win":float(aws>hs)})
        last[home]=dt; last[away]=dt
    return X,yh,ya,dates,rows

def fit(X,y,cut):
    m=HistGradientBoostingRegressor(max_iter=250,learning_rate=.05,max_leaf_nodes=15,l2_regularization=2,random_state=42)
    m.fit(X[:cut],y[:cut]); p=m.predict(X[cut:]); actual=y[cut:]
    residual = actual - p
    metrics = {"mae":float(mean_absolute_error(actual,p)),
               "rmse":float(math.sqrt(mean_squared_error(actual,p))),
               "residual_std":float(np.std(residual,ddof=1)) if len(residual)>1 else float(np.std(residual)),
               "r2":float(r2_score(actual,p)) if len(actual)>1 else None,
               "test_samples":int(len(actual))}
    # Keep the chronological holdout metrics above, then refit the deployable model on all eligible pre-event rows.
    m.fit(X,y)
    return m,metrics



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
    """Read prior match-analysis records without leaking uncalibrated picks into score fitting."""
    import glob
    paths = sorted(glob.glob(str(ROOT / "data" / "training" / "analysis-feedback-*.jsonl")))
    rows, malformed = [], 0
    for path in paths:
        with open(path, encoding="utf-8") as handle:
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
        "files": [Path(p).name for p in paths],
        "record_count": len(records),
        "result_known_count": sum(r.get("label_status") == "result_known" for r in records),
        "prediction_missing_count": sum(r.get("label_status") == "result_known_prediction_missing" for r in records),
        "production_calibration_eligible_count": sum(r.get("production_model_fit_eligible") is True for r in records),
        "malformed_lines": malformed,
        "settlement_ledger": load_settlement_ledger(),
        "policy": "Feedback records are ingested for audit and future market calibration; only explicitly eligible production probabilities may fit a betting calibrator. They are not added to score-model fitting.",
    }




def build_live_features(games, home_team, away_team, event_time):
    """Build the training-identical 17-feature vector from strictly pre-tip CBA games."""
    target = event_time if isinstance(event_time, datetime) else datetime.fromisoformat(str(event_time).replace("Z", "+00:00"))
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    history = defaultdict(lambda: deque(maxlen=10))
    last = {}
    excluded_future = 0
    for game in sorted(games, key=game_time):
        if not final(game):
            continue
        dt = game_time(game)
        if dt >= target:
            excluded_future += 1
            continue
        home = team_name(game.get("home_team"))
        away = team_name(game.get("visitor_team"))
        hs, aws = float(game["home_team_score"]), float(game["visitor_team_score"])
        history[home].append({"pf": hs, "pa": aws, "win": float(hs > aws)})
        history[away].append({"pf": aws, "pa": hs, "win": float(aws > hs)})
        last[home] = dt
        last[away] = dt

    def form(team):
        rows = list(history[team])
        if len(rows) < 5:
            return None
        r5, r10 = rows[-5:], rows[-10:]
        rest = (target.date() - last[team].date()).days if team in last else 7
        return {
            "pf5": float(np.mean([x["pf"] for x in r5])),
            "pa5": float(np.mean([x["pa"] for x in r5])),
            "pf10": float(np.mean([x["pf"] for x in r10])),
            "pa10": float(np.mean([x["pa"] for x in r10])),
            "win10": float(np.mean([x["win"] for x in r10])),
            "rest": float(min(max(rest, 0), 7)),
            "games": float(len(rows)),
        }
    h, a = form(home_team), form(away_team)
    if h is None or a is None:
        raise ValueError("insufficient pregame CBA history: each team needs at least five completed games")
    vector = [[h["pf5"], h["pa5"], h["pf10"], h["pa10"], h["win10"], h["rest"], h["games"],
               a["pf5"], a["pa5"], a["pf10"], a["pa10"], a["win10"], a["rest"], a["games"],
               h["pf5"]-a["pf5"], h["pa5"]-a["pa5"], h["win10"]-a["win10"]]]
    return np.asarray(vector, dtype=float), {
        "as_of": target.isoformat(), "excluded_future_or_same_time_games": excluded_future,
        "home_history_games": len(history[home_team]), "away_history_games": len(history[away_team]),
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


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sport",choices=("nba","cba"),required=True)
    ap.add_argument("--first-season",type=int,default=2015); ap.add_argument("--last-season",type=int,default=2026)
    ap.add_argument("--request-delay",type=float,default=1.0)
    ap.add_argument("--cache-if-present",action="store_true",help="use verified local completed-game cache to avoid slow full API pagination")
    a=ap.parse_args()
    cache_path=ROOT/"data"/"training"/"completed-games-cache.jsonl"
    if a.cache_if_present and cache_path.exists():
        games=load_cached_games(cache_path,a.sport)
        print(f"Loaded {len(games)} raw completed games from immutable local cache: {cache_path}")
    elif a.cache_if_present:
        raise RuntimeError("Immutable completed-games-cache.jsonl is missing; refusing to retrain from derived feature rows.")
    else:
        games=fetch_games(a.sport,a.first_season,a.last_season,a.request_delay)
        cache_path.parent.mkdir(parents=True,exist_ok=True)
        cache_path.write_text("".join(json.dumps(g,ensure_ascii=False)+"\\n" for g in games),encoding="utf-8")
    X,yh,ya,dates,rows=make_examples(games)
    if len(X)<150: raise RuntimeError(f"Only {len(X)} usable rows; need >=150 for a first training run")
    X=np.asarray(X,float); yh=np.asarray(yh,float); ya=np.asarray(ya,float); n=len(X); hold=int(n*.8)
    if hold<100 or n-hold<30: raise RuntimeError("Not enough data for chronological holdout")
    folds=[]
    for train_fraction in (.55,.65,.75):
        cut=int(hold*train_fraction/.8); end=min(hold,cut+max(1,int(n*.08)))
        if cut>=80 and end>cut:
            _,hm=fit(X[:end],yh[:end],cut); _,am=fit(X[:end],ya[:end],cut)
            folds.append({"train_samples":cut,"validation_samples":end-cut,"home":hm,"away":am})
    hm,hmx=fit(X,yh,hold); am,amx=fit(X,ya,hold)
    # Correlation is estimated only on the untouched chronological holdout residuals.
    hval=HistGradientBoostingRegressor(max_iter=250,learning_rate=.05,max_leaf_nodes=15,l2_regularization=2,random_state=42).fit(X[:hold],yh[:hold])
    aval=HistGradientBoostingRegressor(max_iter=250,learning_rate=.05,max_leaf_nodes=15,l2_regularization=2,random_state=42).fit(X[:hold],ya[:hold])
    hres=yh[hold:]-hval.predict(X[hold:]); ares=ya[hold:]-aval.predict(X[hold:])
    residual_correlation=float(np.corrcoef(hres,ares)[0,1]) if len(hres)>1 and np.std(hres)>1e-9 and np.std(ares)>1e-9 else 0.0
    if not math.isfinite(residual_correlation): residual_correlation=0.0
    residual_correlation=float(np.clip(residual_correlation,-0.8,0.8))
    data=ROOT/"data"/"training"; models=ROOT/"models"; data.mkdir(parents=True,exist_ok=True); models.mkdir(parents=True,exist_ok=True)
    with (data/"games.jsonl").open("w",encoding="utf-8") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    bundle={"sport":a.sport,"model_version":a.sport.upper()+"-SCORE-V1","features":FEATURES,
            "home_score_model":hm,"away_score_model":am,"training_samples":n,"first_event":dates[0],"last_event":dates[-1],
            "source":"BALLDONTLIE completed games API","market_labels_available":False}
    joblib.dump(bundle,models/"score_model.joblib")
    metrics={"sport":a.sport,"model_version":bundle["model_version"],"source":bundle["source"],
             "api_games_fetched":len(games),"usable_pregame_rows":n,"first_event":dates[0],"last_event":dates[-1],
             "feature_count":len(FEATURES),"target":["home_score","away_score"],"market_labels_available":False,
             "analysis_feedback_pool":load_analysis_feedback_pool(),
             "error_analysis_pool":load_error_analysis_pool(),
             "walk_forward_folds":folds,"final_holdout":{"train_samples":hold,"test_samples":n-hold,"home_score":hmx,"away_score":amx,
             "residual_correlation":residual_correlation},
             "status":"TRAINED_SCORE_BASELINE_NOT_BETTING_CALIBRATED","created_at":datetime.now(timezone.utc).isoformat(),
             "limitations":["No historical odds labels: no ATS/total betting probabilities or ROI claims.","Features use only games completed before each tip-off."]}
    (models/"training_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
