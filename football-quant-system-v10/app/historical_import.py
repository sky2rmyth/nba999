"""License-gated CSV ingestion for historical football results and pre-match odds.

Input files must already be lawfully obtained. This module does not scrape websites,
bypass access controls, or infer missing odds. Only canonical CSV columns are accepted.
"""
from __future__ import annotations
import csv, hashlib, json, sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS historical_matches(
 row_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, competition_id TEXT NOT NULL,
 season TEXT, event_id TEXT NOT NULL, event_time TEXT NOT NULL,
 home_team TEXT NOT NULL, away_team TEXT NOT NULL,
 home_score INTEGER NOT NULL, away_score INTEGER NOT NULL,
 half_home_score INTEGER, half_away_score INTEGER,
 neutral_venue INTEGER, stage TEXT, raw_json TEXT NOT NULL,
 imported_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_hist_comp_time ON historical_matches(competition_id,event_time);
CREATE INDEX IF NOT EXISTS idx_hist_teams_time ON historical_matches(home_team,away_team,event_time);
CREATE TABLE IF NOT EXISTS historical_odds(
 row_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, event_id TEXT NOT NULL,
 competition_id TEXT NOT NULL, bookmaker TEXT NOT NULL, market TEXT NOT NULL,
 selection TEXT NOT NULL, line REAL, odds_decimal REAL NOT NULL,
 quote_time TEXT NOT NULL, phase TEXT NOT NULL, raw_json TEXT NOT NULL,
 imported_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_odds_event ON historical_odds(event_id,market,quote_time);
CREATE TABLE IF NOT EXISTS import_audit(
 id INTEGER PRIMARY KEY AUTOINCREMENT, source_id TEXT NOT NULL, file_name TEXT NOT NULL,
 file_sha256 TEXT NOT NULL, rows_seen INTEGER NOT NULL, rows_imported INTEGER NOT NULL,
 rows_rejected INTEGER NOT NULL, detail_json TEXT NOT NULL, imported_at TEXT NOT NULL);
"""

MATCH_REQUIRED = {"source_id","competition_id","event_id","event_time","home_team","away_team","home_score","away_score"}
ODDS_REQUIRED = {"source_id","competition_id","event_id","event_time","bookmaker","market","selection","odds_decimal","quote_time","phase"}

def _utc(value: str) -> datetime:
    dt=datetime.fromisoformat(value.replace("Z","+00:00"))
    if dt.tzinfo is None: raise ValueError("timestamps must include timezone")
    return dt.astimezone(timezone.utc)

def _digest(value: dict) -> str:
    raw=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))
    return hashlib.sha256(raw.encode()).hexdigest()

def init_db(path: str) -> None:
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(path) as db: db.executescript(SCHEMA)

def import_csv(path: str, database: str, *, dataset_kind: str,
               ml_authorized: bool, expected_source_id: str, license_reference: str) -> dict:
    """Import canonical matches.csv or odds.csv only after explicit rights confirmation."""
    if not ml_authorized:
        raise PermissionError("ML use is not confirmed by the dataset licence; import blocked")
    if not license_reference or not license_reference.strip():
        raise PermissionError("A concrete licence URL or licence document reference is required")
    if dataset_kind not in {"matches","odds"}: raise ValueError("dataset_kind must be matches or odds")
    init_db(database)
    file_path=Path(path)
    file_hash=hashlib.sha256(file_path.read_bytes()).hexdigest()
    seen=inserted=rejected=0
    reject_reasons={}
    reject_examples=[]
    now=datetime.now(timezone.utc).isoformat()
    with file_path.open("r",encoding="utf-8-sig",newline="") as f, sqlite3.connect(database) as db:
        reader=csv.DictReader(f)
        required=MATCH_REQUIRED if dataset_kind=="matches" else ODDS_REQUIRED
        missing=required-set(reader.fieldnames or [])
        if missing: raise ValueError(f"missing canonical columns: {sorted(missing)}")
        for row in reader:
            seen+=1
            try:
                if row["source_id"] != expected_source_id: raise ValueError("source_id mismatch")
                if dataset_kind=="matches":
                    _utc(row["event_time"])
                    hs=int(row["home_score"]); aws=int(row["away_score"])
                    if hs<0 or aws<0: raise ValueError("negative score")
                    payload={k:(row.get(k) or None) for k in reader.fieldnames}
                    rid=_digest(payload)
                    db.execute("""INSERT OR IGNORE INTO historical_matches VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (rid,row["source_id"],row["competition_id"],row.get("season") or None,row["event_id"],
                       _utc(row["event_time"]).isoformat(),row["home_team"],row["away_team"],hs,aws,
                       int(row["half_home_score"]) if row.get("half_home_score") else None,
                       int(row["half_away_score"]) if row.get("half_away_score") else None,
                       int(row["neutral_venue"]) if row.get("neutral_venue") else None,
                       row.get("stage") or None,json.dumps(payload,ensure_ascii=False,sort_keys=True),now))
                else:
                    odds=float(row["odds_decimal"])
                    if odds<=1: raise ValueError("decimal odds must be > 1")
                    phase=row["phase"].strip().lower()
                    if phase not in {"opening","pre_match","closing"}: raise ValueError("in-play or unknown phase excluded")
                    qt=_utc(row["quote_time"])
                    kickoff=_utc(row["event_time"])
                    if qt>=kickoff: raise ValueError("quote is not pre-kickoff")
                    payload={k:(row.get(k) or None) for k in reader.fieldnames}
                    rid=_digest(payload)
                    db.execute("""INSERT OR IGNORE INTO historical_odds VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (rid,row["source_id"],row["event_id"],row["competition_id"],row["bookmaker"],
                       row["market"],row["selection"],float(row["line"]) if row.get("line") else None,
                       odds,qt.isoformat(),phase,json.dumps(payload,ensure_ascii=False,sort_keys=True),now))
                inserted += db.execute("SELECT changes()").fetchone()[0]
            except Exception as exc:
                rejected+=1
                reason=f"{type(exc).__name__}: {exc}"
                reject_reasons[reason]=reject_reasons.get(reason,0)+1
                if len(reject_examples)<50:
                    reject_examples.append({"row_number":seen+1,"reason":reason})
        db.execute("""INSERT INTO import_audit(source_id,file_name,file_sha256,rows_seen,rows_imported,
          rows_rejected,detail_json,imported_at) VALUES(?,?,?,?,?,?,?,?)""",
          (expected_source_id,file_path.name,file_hash,seen,inserted,rejected,
           json.dumps({"dataset_kind":dataset_kind,"ml_authorized_asserted_by_caller":True,
             "license_reference":license_reference.strip(),"reject_reasons":reject_reasons,
             "reject_examples":reject_examples},ensure_ascii=False,sort_keys=True),now))
    return {"dataset_kind":dataset_kind,"rows_seen":seen,"rows_imported":inserted,
            "rows_rejected":rejected,"reject_reasons":reject_reasons,
            "reject_examples":reject_examples,"file_sha256":file_hash,
            "license_reference":license_reference.strip()}

def dataset_counts(database: str) -> dict:
    with sqlite3.connect(database) as db:
        return {t:db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("historical_matches","historical_odds","import_audit")}


def load_history_games(database: str, competition_id: str, before: str) -> list[dict]:
    """Load only same-competition results strictly before kickoff for the V10 fitter."""
    init_db(database)
    cutoff=_utc(before).isoformat()
    with sqlite3.connect(database) as db:
        db.row_factory=sqlite3.Row
        rows=db.execute("""SELECT event_id,event_time,home_team,away_team,home_score,away_score
          FROM historical_matches WHERE competition_id=? AND event_time<? ORDER BY event_time""",
          (competition_id,cutoff)).fetchall()
    return [{"sport":"football","competition_id":competition_id,**dict(r)} for r in rows]
