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
            db.execute("INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                       ("snapshot",snapshot["snapshot_id"],"created",_json({"sha256":digest}),_now()))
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

    def counts(self):
        with self.connect() as db:
            return {"snapshots":db.execute("SELECT COUNT(*) FROM page_snapshots").fetchone()[0],
                    "predictions":db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0],
                    "settlements":db.execute("SELECT COUNT(*) FROM settlements").fetchone()[0]}
