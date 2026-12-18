"""Append-only SQLite dataset store for CBA V10 only."""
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
 snapshot_id TEXT PRIMARY KEY, sport TEXT NOT NULL CHECK(sport='cba'),
 competition TEXT NOT NULL, event_id TEXT NOT NULL, event_time TEXT NOT NULL,
 captured_at TEXT NOT NULL, home_team TEXT NOT NULL, away_team TEXT NOT NULL,
 source_url TEXT, source_page_title TEXT, raw_content TEXT, raw_sha256 TEXT,
 normalized_json TEXT NOT NULL, missing_fields_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cba_snapshots_event ON page_snapshots(event_id,captured_at);
CREATE TABLE IF NOT EXISTS predictions (
 prediction_id TEXT PRIMARY KEY, snapshot_id TEXT NOT NULL REFERENCES page_snapshots(snapshot_id),
 sport TEXT NOT NULL CHECK(sport='cba'), model_name TEXT NOT NULL, model_version TEXT NOT NULL,
 code_commit TEXT, market TEXT NOT NULL CHECK(market IN ('spread','total','moneyline')),
 selection TEXT NOT NULL, line REAL NOT NULL, odds REAL, model_probability REAL,
 market_probability REAL, edge REAL, expected_value REAL, decision TEXT NOT NULL,
 decision_reason TEXT, simulation_runs INTEGER NOT NULL DEFAULT 0, random_seed INTEGER,
 predicted_at TEXT NOT NULL, prediction_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settlements (
 prediction_id TEXT PRIMARY KEY REFERENCES predictions(prediction_id),
 status TEXT NOT NULL CHECK(status IN ('pending','win','loss','push','void')),
 home_score REAL, away_score REAL, settled_at TEXT NOT NULL, settlement_note TEXT
);
CREATE TABLE IF NOT EXISTS audit_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT, entity_type TEXT NOT NULL, entity_id TEXT NOT NULL,
 action TEXT NOT NULL, detail_json TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class DatasetStore:
    """CBA-only immutable archive; use a separate DB file from NBA."""

    def __init__(self, database: str | Path):
        self.database = str(database)
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def save_snapshot(self, snapshot: dict[str, Any], raw_content: str | None = None) -> str:
        if str(snapshot.get("sport", "")).lower() != "cba":
            raise ValueError("CBA store rejects non-CBA snapshots")
        digest = hashlib.sha256(raw_content.encode("utf-8")).hexdigest() if raw_content is not None else None
        now = now_utc()
        with self.connect() as db:
            db.execute("""INSERT INTO page_snapshots
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                snapshot["snapshot_id"], "cba", snapshot["competition"], snapshot["event_id"],
                snapshot["event_time"], snapshot["captured_at"], snapshot["home_team"],
                snapshot["away_team"], snapshot.get("source_url"), snapshot.get("source_page_title"),
                raw_content, digest, canonical_json(snapshot),
                canonical_json(snapshot.get("missing_fields", [])), now))
            db.execute("INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                       ("snapshot", snapshot["snapshot_id"], "created",
                        canonical_json({"raw_sha256": digest}), now))
        return digest or ""

    def save_prediction(self, p: dict[str, Any]) -> None:
        required = ("prediction_id","snapshot_id","sport","model_name","model_version",
                    "market","selection","line","decision")
        missing = [k for k in required if p.get(k) is None]
        if missing:
            raise ValueError("missing prediction fields: " + ", ".join(missing))
        if p["sport"] != "cba":
            raise ValueError("CBA store rejects non-CBA predictions")
        if p["market"] not in {"spread","total","moneyline"}:
            raise ValueError("unsupported market")
        now = now_utc()
        with self.connect() as db:
            row = db.execute("SELECT sport FROM page_snapshots WHERE snapshot_id=?",
                             (p["snapshot_id"],)).fetchone()
            if row is None or row["sport"] != "cba":
                raise ValueError("prediction must reference an existing CBA snapshot")
            db.execute("""INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                p["prediction_id"],p["snapshot_id"],"cba",p["model_name"],p["model_version"],
                p.get("code_commit"),p["market"],p["selection"],float(p["line"]),p.get("odds"),
                p.get("model_probability"),p.get("market_probability"),p.get("edge"),
                p.get("expected_value"),p["decision"],p.get("decision_reason"),
                int(p.get("simulation_runs",0)),p.get("random_seed"),p.get("predicted_at",now),
                canonical_json(p)))
            db.execute("INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                       ("prediction",p["prediction_id"],"created",
                        canonical_json({"snapshot_id":p["snapshot_id"]}),now))

    def settle(self, prediction_id: str, status: str, home_score: float | None = None,
               away_score: float | None = None, note: str | None = None) -> None:
        if status not in {"pending","win","loss","push","void"}:
            raise ValueError("invalid settlement status")
        now = now_utc()
        with self.connect() as db:
            db.execute("INSERT INTO settlements VALUES(?,?,?,?,?,?)",
                       (prediction_id,status,home_score,away_score,now,note))
            db.execute("INSERT INTO audit_events(entity_type,entity_id,action,detail_json,created_at) VALUES(?,?,?,?,?)",
                       ("prediction",prediction_id,"settled",
                        canonical_json({"status":status,"home_score":home_score,
                                        "away_score":away_score,"note":note}),now))

    def dataset_counts(self) -> dict[str,int]:
        with self.connect() as db:
            return {"snapshots":db.execute("SELECT COUNT(*) FROM page_snapshots").fetchone()[0],
                    "predictions":db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0],
                    "settlements":db.execute("SELECT COUNT(*) FROM settlements").fetchone()[0]}

    def export_jsonl(self, output: str | Path) -> int:
        with self.connect() as db, open(output,"w",encoding="utf-8") as stream:
            rows=db.execute("""SELECT p.prediction_json,s.normalized_json,s.raw_sha256,
                z.status,z.home_score,z.away_score FROM predictions p
                JOIN page_snapshots s ON s.snapshot_id=p.snapshot_id
                LEFT JOIN settlements z ON z.prediction_id=p.prediction_id
                ORDER BY p.predicted_at""").fetchall()
            for r in rows:
                record={"prediction":json.loads(r["prediction_json"]),
                        "snapshot":json.loads(r["normalized_json"]),"raw_sha256":r["raw_sha256"],
                        "settlement":None if r["status"] is None else
                        {"status":r["status"],"home_score":r["home_score"],"away_score":r["away_score"]}}
                stream.write(canonical_json(record)+"\n")
            return len(rows)
