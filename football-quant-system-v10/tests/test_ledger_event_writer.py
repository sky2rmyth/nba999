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

from scripts.ledger_event_writer import settle_result

def test_verified_result_settles_recommendations_and_quarter_line(tmp_path):
    root = Path(tmp_path)
    pred_dir = root / "data/events/predictions"
    pred_dir.mkdir(parents=True)
    pred = {"sport":"football","event_type":"prediction","prediction_id":"f-1",
      "match_id":"F-100","snapshot_id":"snap-1","home_team":"主队","away_team":"客队",
      "model_version":"V10","decision":"PASS",
      "simulation":{"runs":1000,"seed":7,"source":"test","parameters":{"total_line":2.75}},
      "recommendations":[
        {"market":"asian_handicap","selection":"客队 +0.25","decision":"PASS"},
        {"market":"total","selection":"小于1.75球","decision":"PASS"}]}
    (pred_dir/"f-1.json").write_text(json.dumps(pred,ensure_ascii=False),encoding="utf-8")
    result = {"sport":"football","status":"final","match_id":"F-100",
      "home_team":"主队","away_team":"客队","final_score":{"home":1,"away":1},
      "source_url":"https://example.org/official-match-report","verified_at":"2026-12-19T00:00:00Z"}
    out = settle_result(result,root)
    assert out["created"] == 2
    rows = [json.loads(p.read_text()) for p in (root/"data/events/settlements").glob("*.json")]
    by_market = {x["market"]:x for x in rows}
    assert by_market["asian_handicap"]["line"] == -0.25
    assert by_market["asian_handicap"]["status"] == "half_win"
    assert by_market["total"]["line"] == 1.75
    assert by_market["total"]["status"] == "half_loss"

def test_v11_nested_prediction_event_matches_verified_result(tmp_path):
    root = Path(tmp_path)
    pred_dir = root / "data/events/predictions"
    pred_dir.mkdir(parents=True)
    nested = {"sport":"football","prediction_id":"football-v11-1","event_id":"F-101",
      "snapshot_id":"football-snap-F-101","home_team":"Home","away_team":"Away",
      "model_version":"FOOTBALL-V11","market":"total","selection":"UNDER",
      "line":2.5,"decision":"DIRECTIONAL_LEAN_ONLY"}
    event = {"event_type":"prediction","sport":"football","event_id":"prediction:football-v11-1",
      "prediction_id":"football-v11-1","snapshot_id":nested["snapshot_id"],
      "model_version":"FOOTBALL-V11","market":"total","selection":"UNDER",
      "decision":"DIRECTIONAL_LEAN_ONLY","simulation":{"runs":10000,"seed":7,"parameters":{}},
      "recommendations":[{"market":"total","selection":"UNDER","decision":"DIRECTIONAL_LEAN_ONLY"}],
      "prediction":nested}
    (pred_dir/"football-v11-1.json").write_text(json.dumps(event),encoding="utf-8")
    result = {"sport":"football","status":"final","match_id":"F-101",
      "home_team":"Home","away_team":"Away","final_score":{"home":1,"away":0},
      "source_url":"https://example.org/score","verified_at":"2026-12-19T00:00:00Z"}
    out = settle_result(result,root)
    assert out["matched_predictions"] == 1
    item = json.loads(next((root/"data/events/settlements").glob("*.json")).read_text())
    assert item["market"] == "total" and item["selection"] == "UNDER"
    assert item["line"] == 2.5 and item["status"] == "win"
