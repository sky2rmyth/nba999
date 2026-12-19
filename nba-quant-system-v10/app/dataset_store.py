"""Append-only SQLite store for auditable pregame datasets (standard library only)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS page_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    sport TEXT NOT NULL CHECK (sport IN ('nba','cba')),
    competition TEXT NOT NULL,
    event_id TEXT NOT NULL,
    event_time TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    source_url TEXT,
    source_page_title TEXT,
    raw_content TEXT,
    raw_sha256 TEXT,
    normalized_json TEXT NOT NULL,
    missing_fields_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snapshots_event_time
    ON page_snapshots(sport, event_id, captured_at);
CREATE TABLE IF NOT EXISTS market_observations (
 snapshot_id TEXT NOT NULL REFERENCES page_snapshots(snapshot_id),
 source_company TEXT NOT NULL, market TEXT NOT NULL CHECK(market IN ('spread','total','moneyline')),
 period TEXT NOT NULL, timing TEXT NOT NULL CHECK(timing IN ('opening','live','closing')),
 raw_line REAL, normalized_line REAL NOT NULL, home_odds REAL, away_odds REAL,
 over_odds REAL, under_odds REAL, direction_verified INTEGER NOT NULL,
 source_label TEXT, source_row_json TEXT NOT NULL,
 PRIMARY KEY(snapshot_id,source_company,market,period,timing)
);
CREATE INDEX IF NOT EXISTS idx_nba_market_history ON market_observations(market,timing,source_company);
CREATE TABLE IF NOT EXISTS historical_results (
 snapshot_id TEXT NOT NULL REFERENCES page_snapshots(snapshot_id),
 historical_event_id TEXT NOT NULL, competition TEXT, match_date TEXT,
 home_team TEXT NOT NULL, away_team TEXT NOT NULL, home_score REAL NOT NULL,
 away_score REAL NOT NULL, total_points REAL NOT NULL, raw_spread REAL NOT NULL,
 normalized_home_spread REAL NOT NULL, home_cover_result TEXT NOT NULL,
 source_reported_ats TEXT, total_line REAL NOT NULL, total_result TEXT NOT NULL,
 source_reported_total TEXT, source_company TEXT NOT NULL, source_row_json TEXT NOT NULL,
 PRIMARY KEY(snapshot_id,historical_event_id,source_company)
);
CREATE INDEX IF NOT EXISTS idx_nba_historical_market_labels
 ON historical_results(competition,match_date,home_cover_result,total_result);
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL REFERENCES page_snapshots(snapshot_id),
    sport TEXT NOT NULL CHECK (sport IN ('nba','cba')),
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    code_commit TEXT,
    market TEXT NOT NULL CHECK (market IN ('spread','total','moneyline')),
    selection TEXT NOT NULL,
    line REAL NOT NULL,
    odds REAL,
    model_probability REAL,
    market_probability REAL,
    edge REAL,
    expected_value REAL,
    decision TEXT NOT NULL,
    decision_reason TEXT,
    simulation_runs INTEGER NOT NULL DEFAULT 0,
    random_seed INTEGER,
    predicted_at TEXT NOT NULL,
    prediction_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_snapshot ON predictions(snapshot_id);
CREATE TABLE IF NOT EXISTS settlements (
    prediction_id TEXT PRIMARY KEY REFERENCES predictions(prediction_id),
    status TEXT NOT NULL CHECK (status IN ('pending','win','loss','push','void')),
    home_score REAL,
    away_score REAL,
    settled_at TEXT NOT NULL,
    settlement_note TEXT
);
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    action TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class DatasetStore:
    """SQLite archive. Snapshot, prediction and settlement writes are append-only."""

    def __init__(self, database: str | Path):
        self.database = str(database)
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def save_snapshot(self, snapshot: dict[str, Any], raw_content: str | None = None) -> str:
        sid = str(snapshot["snapshot_id"])
        sport = str(snapshot["sport"]).lower()
        if sport not in {"nba", "cba"}:
            raise ValueError("sport must be nba or cba; other sports require isolated stores")
        digest = hashlib.sha256(raw_content.encode("utf-8")).hexdigest() if raw_content is not None else None
        now = utc_now()
        values = (
            sid, sport, str(snapshot["competition"]), str(snapshot["event_id"]),
            str(snapshot["event_time"]), str(snapshot["captured_at"]),
            str(snapshot["home_team"]), str(snapshot["away_team"]),
            snapshot.get("source_url"), snapshot.get("source_page_title"),
            raw_content, digest, canonical_json(snapshot),
            canonical_json(snapshot.get("missing_fields", [])), now,
        )
        with self.connect() as db:
            db.execute(
                """INSERT INTO page_snapshots
                (snapshot_id,sport,competition,event_id,event_time,captured_at,home_team,away_team,
                 source_url,source_page_title,raw_content,raw_sha256,normalized_json,
                 missing_fields_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                values,
            )
            for market in snapshot.get("markets", []):
                company = market.get("source_company") or market.get("source_label")
                if not company:
                    continue
                db.execute("""INSERT INTO market_observations
                (snapshot_id,source_company,market,period,timing,raw_line,normalized_line,
                 home_odds,away_odds,over_odds,under_odds,direction_verified,source_label,source_row_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                    sid, str(company), market["market"], market.get("period", "full_game"),
                    market.get("timing", "live"), market.get("raw_line"), float(market["line"]),
                    market.get("home_odds"), market.get("away_odds"), market.get("over_odds"),
                    market.get("under_odds"), int(bool(market.get("direction_verified", False))),
                    market.get("source_label"), canonical_json(market.get("source_row", []))))
            for result in snapshot.get("historical_results", []):
                db.execute("""INSERT OR IGNORE INTO historical_results
                (snapshot_id,historical_event_id,competition,match_date,home_team,away_team,
                 home_score,away_score,total_points,raw_spread,normalized_home_spread,
                 home_cover_result,source_reported_ats,total_line,total_result,
                 source_reported_total,source_company,source_row_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                    sid, str(result["historical_event_id"]), result.get("competition"),
                    result.get("match_date"), result["home_team"], result["away_team"],
                    float(result["home_score"]), float(result["away_score"]),
                    float(result["total_points"]), float(result["raw_spread"]),
                    float(result["normalized_home_spread"]), result["home_cover_result"],
                    result.get("source_reported_ats"), float(result["total_line"]),
                    result["total_result"], result.get("source_reported_total"),
                    result.get("source_company") or "unknown",
                    canonical_json(result.get("source_row", []))))
            db.execute(
                "INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                ("snapshot", sid, "created",
                 canonical_json({"raw_sha256": digest,
                                 "market_observations": len(snapshot.get("markets", [])),
                                 "historical_results": len(snapshot.get("historical_results", []))}), now),
            )
        return digest or ""

    def save_prediction(self, prediction: dict[str, Any]) -> None:
        required = ("prediction_id", "snapshot_id", "sport", "model_name", "model_version",
                    "market", "selection", "line", "decision")
        missing = [key for key in required if prediction.get(key) is None]
        if missing:
            raise ValueError("missing prediction fields: " + ", ".join(missing))
        sport = str(prediction["sport"]).lower()
        if sport not in {"nba", "cba"}:
            raise ValueError("sport must be nba or cba")
        now = utc_now()
        with self.connect() as db:
            row = db.execute("SELECT sport FROM page_snapshots WHERE snapshot_id=?",
                             (prediction["snapshot_id"],)).fetchone()
            if row is None:
                raise ValueError("prediction references an unknown snapshot")
            if row["sport"] != sport:
                raise ValueError("prediction sport does not match snapshot sport")
            db.execute(
                """INSERT INTO predictions
                (prediction_id,snapshot_id,sport,model_name,model_version,code_commit,market,
                 selection,line,odds,model_probability,market_probability,edge,expected_value,
                 decision,decision_reason,simulation_runs,random_seed,predicted_at,prediction_json)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (prediction["prediction_id"], prediction["snapshot_id"], sport,
                 prediction["model_name"], prediction["model_version"], prediction.get("code_commit"),
                 prediction["market"], prediction["selection"], float(prediction["line"]),
                 prediction.get("odds"), prediction.get("model_probability"),
                 prediction.get("market_probability"), prediction.get("edge"),
                 prediction.get("expected_value"), prediction["decision"],
                 prediction.get("decision_reason"), int(prediction.get("simulation_runs", 0)),
                 prediction.get("random_seed"), prediction.get("predicted_at", now),
                 canonical_json(prediction)),
            )
            db.execute(
                "INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                ("prediction", str(prediction["prediction_id"]), "created",
                 canonical_json({"snapshot_id": prediction["snapshot_id"]}), now),
            )

        _p = prediction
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
            "event_type": "prediction", "sport": "nba",
            "event_id": "prediction:" + str(_p["prediction_id"]),
            "prediction_id": _p["prediction_id"], "snapshot_id": _p["snapshot_id"],
            "model_version": _p["model_version"], "market": _p["market"],
            "selection": _p["selection"], "decision": _p.get("decision", _p["selection"]),
            "simulation": {"runs": _runs, "seed": _seed,
                           "parameters": _p.get("score_parameters", {}),
                           "outputs": _sim},
            "recommendations": _recommendations, "prediction": _p,
        })

    def settle(self, prediction_id: str, status: str, home_score: float | None = None,
               away_score: float | None = None, note: str | None = None) -> None:
        if status not in {"pending", "win", "loss", "push", "void"}:
            raise ValueError("invalid settlement status")
        now = utc_now()
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO settlements(prediction_id,status,home_score,away_score,settled_at,settlement_note) VALUES(?,?,?,?,?,?)",
                (prediction_id, status, home_score, away_score, now, note),
            )
            db.execute(
                "INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                ("prediction", prediction_id, "settled",
                 canonical_json({"status": status, "home_score": home_score,
                                 "away_score": away_score, "note": note}), now),
            )

        _emit_event_file(self.database, {
            "event_type": "settlement", "sport": "nba",
            "event_id": f"settlement:{prediction_id}:{status}:{home_score}:{away_score}",
            "prediction_id": prediction_id, "status": status,
            "home_score": home_score, "away_score": away_score, "note": note,
        })

    def dataset_counts(self) -> dict[str, int]:
        with self.connect() as db:
            return {
                "snapshots": db.execute("SELECT COUNT(*) FROM page_snapshots").fetchone()[0],
                "predictions": db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0],
                "settlements": db.execute("SELECT COUNT(*) FROM settlements").fetchone()[0],
            }

    def market_observation_count(self) -> int:
        with self.connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM market_observations").fetchone()[0])

    def historical_result_count(self) -> int:
        with self.connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM historical_results").fetchone()[0])

    def export_market_observations(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM market_observations ORDER BY snapshot_id,source_company,market,timing").fetchall()
            return [dict(row) for row in rows]

    def export_historical_results(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM historical_results ORDER BY match_date,historical_event_id").fetchall()
            return [dict(row) for row in rows]

    def export_market_training_rows(self, market: str, source_company: str | None = None) -> list[dict[str, Any]]:
        if market not in {"spread", "total"}:
            raise ValueError("market must be spread or total")
        with self.connect() as db:
            rows = db.execute("""WITH ranked AS (
                SELECT h.*,s.captured_at,ROW_NUMBER() OVER (
                    PARTITION BY h.historical_event_id,h.source_company
                    ORDER BY s.captured_at DESC,h.snapshot_id DESC) rn
                FROM historical_results h JOIN page_snapshots s ON s.snapshot_id=h.snapshot_id
                WHERE (? IS NULL OR h.source_company=?))
                SELECT historical_event_id,competition,match_date,home_team,away_team,
                    home_score,away_score,source_company,captured_at,
                    CASE WHEN ?='spread' THEN normalized_home_spread ELSE total_line END line,
                    CASE WHEN ?='spread' THEN home_cover_result ELSE total_result END result
                FROM ranked WHERE rn=1 ORDER BY match_date,historical_event_id""",
                (source_company,source_company,market,market)).fetchall()
            return [dict(row) for row in rows]

    def export_jsonl(self, output: str | Path) -> int:
        """Export joined training rows; unresolved results remain explicitly pending."""
        with self.connect() as db, open(output, "w", encoding="utf-8") as stream:
            rows = db.execute(
                """SELECT p.prediction_json, s.normalized_json, s.raw_sha256,
                          z.status, z.home_score, z.away_score
                   FROM predictions p JOIN page_snapshots s ON s.snapshot_id=p.snapshot_id
                   LEFT JOIN settlements z ON z.prediction_id=p.prediction_id
                   ORDER BY p.predicted_at"""
            ).fetchall()
            for row in rows:
                stream.write(canonical_json({
                    "prediction": json.loads(row["prediction_json"]),
                    "snapshot": json.loads(row["normalized_json"]),
                    "raw_sha256": row["raw_sha256"],
                    "settlement": None if row["status"] is None else {
                        "status": row["status"], "home_score": row["home_score"],
                        "away_score": row["away_score"],
                    },
                }) + "\n")
            return len(rows)
