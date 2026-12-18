import json
import pytest
from pathlib import Path
from scripts.ledger_event_writer import append_event

def prediction():
    return {"event_type":"prediction","sport":"football","prediction_id":"football-pred-1",
      "snapshot_id":"football-snap-1","model_version":"V10","market":"total","selection":"under",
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
    p={"event_type":"settlement","sport":"football","prediction_id":"football-pred-1",
      "status":"win","home_score":2,"away_score":1}
    assert append_event(p,Path(tmp_path))["added"]==1
    assert append_event(p,Path(tmp_path))["added"]==0
    assert len((Path(tmp_path)/"settlement-ledger.jsonl").read_text().splitlines())==1

def test_cross_sport_rejected(tmp_path):
    p=prediction(); p["sport"]="not-football"
    with pytest.raises(ValueError): append_event(p,Path(tmp_path))

def test_conflicting_event_id_rejected(tmp_path):
    p=prediction(); p["event_id"]="stable-1"; append_event(p,Path(tmp_path))
    q=dict(p,decision="BET")
    with pytest.raises(ValueError): append_event(q,Path(tmp_path))
