"""Append-only SQLite storage for Football V10 snapshots and predictions."""
from __future__ import annotations
import hashlib, json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS page_snapshots(
 snapshot_id TEXT PRIMARY KEY,sport TEXT NOT NULL CHECK(sport='football'),
 competition TEXT NOT NULL,event_id TEXT NOT NULL,event_time TEXT NOT NULL,
 captured_at TEXT NOT NULL,home_team TEXT NOT NULL,away_team TEXT NOT NULL,
 raw_content TEXT,raw_sha256 TEXT,normalized_json TEXT NOT NULL,created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_football_event ON page_snapshots(event_id,captured_at);
CREATE TABLE IF NOT EXISTS market_observations(
 snapshot_id TEXT NOT NULL REFERENCES page_snapshots(snapshot_id),
 source_company TEXT NOT NULL, market TEXT NOT NULL,
 period TEXT NOT NULL,timing TEXT NOT NULL CHECK(timing IN ('opening','live','closing')),
 raw_line REAL,normalized_line REAL,odds_home REAL,odds_draw REAL,odds_away REAL,
 odds_over REAL,odds_under REAL,odds_yes REAL,odds_no REAL,
 direction_verified INTEGER NOT NULL,source_label TEXT,source_row_json TEXT NOT NULL,
 PRIMARY KEY(snapshot_id,source_company,market,period,timing)
);
CREATE INDEX IF NOT EXISTS idx_football_market_history ON market_observations(market,timing,source_company);
CREATE TABLE IF NOT EXISTS historical_results(
 snapshot_id TEXT NOT NULL REFERENCES page_snapshots(snapshot_id),
 historical_event_id TEXT NOT NULL,competition TEXT,match_date TEXT,
 home_team TEXT NOT NULL,away_team TEXT NOT NULL,home_goals INTEGER NOT NULL,
 away_goals INTEGER NOT NULL,total_goals INTEGER NOT NULL,result_1x2 TEXT,
 total_result TEXT,btts_result TEXT,asian_handicap_line REAL,
 asian_handicap_result TEXT,source_company TEXT NOT NULL,source_row_json TEXT NOT NULL,
 PRIMARY KEY(snapshot_id,historical_event_id,source_company)
);
CREATE INDEX IF NOT EXISTS idx_football_historical_results ON historical_results(competition,match_date,result_1x2,total_result);
CREATE TABLE IF NOT EXISTS predictions(
 prediction_id TEXT PRIMARY KEY,snapshot_id TEXT NOT NULL REFERENCES page_snapshots(snapshot_id),
 sport TEXT NOT NULL CHECK(sport='football'),market TEXT NOT NULL,selection TEXT NOT NULL,
 line REAL,odds REAL,model_probability REAL,edge REAL,expected_value REAL,
 model_version TEXT NOT NULL,predicted_at TEXT NOT NULL,prediction_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settlements(
 prediction_id TEXT PRIMARY KEY REFERENCES predictions(prediction_id),
 status TEXT NOT NULL CHECK(status IN ('win','loss','push','void')),
 home_score INTEGER,away_score INTEGER,settled_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit_events(
 id INTEGER PRIMARY KEY AUTOINCREMENT,entity_type TEXT NOT NULL,entity_id TEXT NOT NULL,
 action TEXT NOT NULL,detail_json TEXT NOT NULL,created_at TEXT NOT NULL);
"""


def _emit_event_file(database: str, event: dict[str, Any]) -> None:
    """Persist an immutable event file for the sport-specific GitHub ledger workflow."""
    kind = event["event_type"]
    key = event.get("event_id") or event.get("prediction_id")
    folder = "predictions" if kind == "prediction" else "settlements"
    path = Path(database).parent / "events" / folder / ("".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(key)) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("immutable event id collision; refusing to overwrite")
        return
    path.write_text(content, encoding="utf-8")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))


class FootballDatasetStore:
    def __init__(self,database: str):
        self.database=database
        Path(database).parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db: db.executescript(SCHEMA)

    def connect(self):
        db=sqlite3.connect(self.database); db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def save_snapshot(self,snapshot: dict[str,Any],raw_content: str|None=None):
        if snapshot.get("sport")!="football":
            raise ValueError("football archive rejects non-football snapshots")
        digest=hashlib.sha256(raw_content.encode()).hexdigest() if raw_content is not None else None
        with self.connect() as db:
            db.execute("INSERT INTO page_snapshots VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",(
                snapshot["snapshot_id"],"football",snapshot["competition"],snapshot["event_id"],
                snapshot["event_time"],snapshot["captured_at"],snapshot["home_team"],
                snapshot["away_team"],raw_content,digest,_json(snapshot),_now()))
            for market in snapshot.get("markets", []):
                company = market.get("source_company") or market.get("source_label")
                if not company:
                    continue
                db.execute("""INSERT INTO market_observations
                (snapshot_id,source_company,market,period,timing,raw_line,normalized_line,
                 odds_home,odds_draw,odds_away,odds_over,odds_under,odds_yes,odds_no,
                 direction_verified,source_label,source_row_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                    snapshot["snapshot_id"], str(company), market["market"],
                    market.get("period", "full_match"), market.get("timing", "live"),
                    market.get("raw_line"), market.get("line"),
                    market.get("odds_home"), market.get("odds_draw"), market.get("odds_away"),
                    market.get("odds_over"), market.get("odds_under"), market.get("odds_yes"),
                    market.get("odds_no"), int(bool(market.get("direction_verified", False))),
                    market.get("source_label"), _json(market.get("source_row", []))))
            for result in snapshot.get("historical_results", []):
                db.execute("""INSERT OR IGNORE INTO historical_results
                (snapshot_id,historical_event_id,competition,match_date,home_team,away_team,
                 home_goals,away_goals,total_goals,result_1x2,total_result,btts_result,
                 asian_handicap_line,asian_handicap_result,source_company,source_row_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                    snapshot["snapshot_id"], str(result["historical_event_id"]),
                    result.get("competition"), result.get("match_date"),
                    result["home_team"], result["away_team"], int(result["home_goals"]),
                    int(result["away_goals"]), int(result["home_goals"])+int(result["away_goals"]),
                    result.get("result_1x2"), result.get("total_result"), result.get("btts_result"),
                    result.get("asian_handicap_line"), result.get("asian_handicap_result"),
                    result.get("source_company") or "unknown", _json(result.get("source_row", []))))
            db.execute("INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                       ("snapshot",snapshot["snapshot_id"],"created",
                        _json({"sha256":digest,"market_observations":len(snapshot.get("markets",[])),
                               "historical_results":len(snapshot.get("historical_results",[]))}),_now()))
        return digest

    def save_prediction(self,p: dict[str,Any]):
        if p.get("sport")!="football": raise ValueError("football archive rejects non-football prediction")
        with self.connect() as db:
            if not db.execute("SELECT 1 FROM page_snapshots WHERE snapshot_id=?",(p["snapshot_id"],)).fetchone():
                raise ValueError("prediction must reference archived football snapshot")
            db.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",(
                p["prediction_id"],p["snapshot_id"],"football",p["market"],p["selection"],
                p.get("line"),p.get("odds"),p.get("model_probability"),p.get("edge"),
                p.get("expected_value"),p["model_version"],p["predicted_at"],_json(p)))
            db.execute("INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                       ("prediction",p["prediction_id"],"created",_json({"snapshot_id":p["snapshot_id"]}),_now()))

        _p = p
        _sim = _p.get("simulation") or {}
        _evaluation = _p.get("two_sided_evaluation") or _p.get("evaluation") or {}
        _recommendations = list(_evaluation.get("sides", []))
        _recommendations.append({
            "market": _p.get("market"), "selection": _p.get("selection"),
            "decision": _p.get("decision", _p.get("selection")),
            "diagnostic_candidate": _p.get("diagnostic_candidate"),
            "reason": _p.get("decision_reason"),
        })
        _runs = int(_sim.get("simulation_count", _p.get("simulation_runs", 0)) or 0)
        _seed = _sim.get("random_seed", _p.get("random_seed"))
        if _runs <= 0 or _seed is None:
            raise ValueError("prediction archive requires simulation runs and deterministic seed")
        _emit_event_file(self.database, {
            "event_type": "prediction", "sport": "football",
            "event_id": "prediction:" + str(_p["prediction_id"]),
            "prediction_id": _p["prediction_id"], "snapshot_id": _p["snapshot_id"],
            "model_version": _p["model_version"], "market": _p["market"],
            "selection": _p["selection"], "decision": _p.get("decision", _p["selection"]),
            "simulation": {"runs": _runs, "seed": _seed,
                           "parameters": _p.get("score_parameters", {}),
                           "outputs": _sim},
            "recommendations": _recommendations, "prediction": _p,
        })

    def settle(self, prediction_id: str, status: str, home_score: int | None = None,
               away_score: int | None = None, note: str | None = None) -> None:
        if status not in {"win", "loss", "push", "void"}:
            raise ValueError("invalid settlement status")
        now = _now()
        with self.connect() as db:
            exists = db.execute("SELECT 1 FROM predictions WHERE prediction_id=?", (prediction_id,)).fetchone()
            if exists is None:
                raise ValueError("settlement references an unknown prediction")
            db.execute("INSERT OR REPLACE INTO settlements(prediction_id,status,home_score,away_score,settled_at) VALUES(?,?,?,?,?)",
                       (prediction_id, status, home_score, away_score, now))
            db.execute("INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                       ("prediction", prediction_id, "settled",
                        _json({"status":status,"home_score":home_score,"away_score":away_score,"note":note}), now))
        _emit_event_file(self.database, {
            "event_type": "settlement", "sport": "football",
            "event_id": f"settlement:{prediction_id}:{status}:{home_score}:{away_score}",
            "prediction_id": prediction_id, "status": status,
            "home_score": home_score, "away_score": away_score, "note": note,
        })


    def market_observation_count(self):
        with self.connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM market_observations").fetchone()[0])

    def historical_result_count(self):
        with self.connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM historical_results").fetchone()[0])

    def export_market_observations(self):
        with self.connect() as db:
            return [dict(x) for x in db.execute("SELECT * FROM market_observations ORDER BY snapshot_id,source_company,market,timing").fetchall()]

    def export_historical_results(self):
        with self.connect() as db:
            return [dict(x) for x in db.execute("SELECT * FROM historical_results ORDER BY match_date,historical_event_id").fetchall()]

    def counts(self):
        with self.connect() as db:
            return {"snapshots":db.execute("SELECT COUNT(*) FROM page_snapshots").fetchone()[0],
                    "predictions":db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0],
                    "settlements":db.execute("SELECT COUNT(*) FROM settlements").fetchone()[0]}
