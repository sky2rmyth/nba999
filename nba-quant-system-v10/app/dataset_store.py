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
            db.execute(
                "INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                ("snapshot", sid, "created", canonical_json({"raw_sha256": digest}), now),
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

    def settle(self, prediction_id: str, status: str, home_score: float | None = None,
               away_score: float | None = None, note: str | None = None) -> None:
        if status not in {"pending", "win", "loss", "push", "void"}:
            raise ValueError("invalid settlement status")
        now = utc_now()
        with self.connect() as db:
            db.execute(
                "INSERT INTO settlements(prediction_id,status,home_score,away_score,settled_at,settlement_note) VALUES(?,?,?,?,?,?)",
                (prediction_id, status, home_score, away_score, now, note),
            )
            db.execute(
                "INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                ("prediction", prediction_id, "settled",
                 canonical_json({"status": status, "home_score": home_score,
                                 "away_score": away_score, "note": note}), now),
            )

    def dataset_counts(self) -> dict[str, int]:
        with self.connect() as db:
            return {
                "snapshots": db.execute("SELECT COUNT(*) FROM page_snapshots").fetchone()[0],
                "predictions": db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0],
                "settlements": db.execute("SELECT COUNT(*) FROM settlements").fetchone()[0],
            }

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
