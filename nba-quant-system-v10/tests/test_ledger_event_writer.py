import json
import pytest
from pathlib import Path
from scripts.ledger_event_writer import append_event

def prediction():
    return {"event_type":"prediction","sport":"nba","prediction_id":"nba-pred-1",
      "snapshot_id":"nba-snap-1","model_version":"V10","market":"total","selection":"under",
      "decision":"PASS","simulation":{"runs":50000,"seed":42,"parameters":{"distribution":"poisson"}},
      "recommendations":[{"market":"total","decision":"PASS","reason":"edge below threshold"}]}

def test_prediction_append_and_duplicate_is_idempotent(tmp_path):
    p=prediction()
    assert append_event(p,Path(tmp_path))["status"]=="appended"
    assert append_event(p,Path(tmp_path))["status"]=="duplicate_ignored"
    rows=(Path(tmp_path)/"prediction-ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows)==1
    row=json.loads(rows[0]); assert row["simulation"]["runs"]==50000
    assert row["recommendations"][0]["decision"]=="PASS"

def test_settlement_append_and_duplicate(tmp_path):
    p={"event_type":"settlement","sport":"nba","prediction_id":"nba-pred-1",
      "status":"win","home_score":2,"away_score":1}
    assert append_event(p,Path(tmp_path))["added"]==1
    assert append_event(p,Path(tmp_path))["added"]==0
    assert len((Path(tmp_path)/"settlement-ledger.jsonl").read_text().splitlines())==1

def test_cross_sport_rejected(tmp_path):
    p=prediction(); p["sport"]="not-nba"
    with pytest.raises(ValueError): append_event(p,Path(tmp_path))

def test_conflicting_event_id_rejected(tmp_path):
    p=prediction(); p["event_id"]="stable-1"; append_event(p,Path(tmp_path))
    q=dict(p,decision="BET")
    with pytest.raises(ValueError): append_event(q,Path(tmp_path))

from scripts.ledger_event_writer import settle_result

def test_verified_result_creates_frozen_spread_settlement(tmp_path):
    root = Path(tmp_path)
    pred_dir = root / "data/events/predictions"
    pred_dir.mkdir(parents=True)
    pred = {"sport":"nba","event_type":"prediction","prediction_id":"nba-1",
      "match_number":"NBA-0001","snapshot_id":"snap-1","home_team":"Home","away_team":"Away",
      "model_version":"V10","market":"spread","selection":"NO_BET","line":-4.5,
      "diagnostic_candidate":"AWAY +4.5","simulation":{"runs":1000,"seed":7,"source":"test"}}
    (pred_dir/"nba-1.json").write_text(json.dumps(pred),encoding="utf-8")
    result = {"sport":"nba","status":"final","match_number":"NBA-0001",
      "home_team":"Home","away_team":"Away","final_score":{"home":100,"away":104},
      "source_url":"https://example.org/official-boxscore","verified_at":"2026-12-19T00:00:00Z"}
    out = settle_result(result,root)
    assert out["created"] == 1
    item = json.loads(next((root/"data/events/settlements").glob("*.json")).read_text())
    assert item["status"] == "win" and item["selection"] == "AWAY"
