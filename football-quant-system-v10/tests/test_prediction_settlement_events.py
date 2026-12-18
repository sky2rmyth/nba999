import json
from app.dataset_store import FootballDatasetStore

def test_store_emits_prediction_and_settlement_events(tmp_path):
    db=FootballDatasetStore(str(tmp_path/"football.sqlite"))
    db.save_snapshot({"snapshot_id":"s1","sport":"football","competition":"Serie A","event_id":"e1",
      "event_time":"2026-12-20T00:00:00Z","captured_at":"2026-12-19T00:00:00Z",
      "home_team":"A","away_team":"B","markets":[]})
    p={"prediction_id":"p1","snapshot_id":"s1","sport":"football","market":"total",
      "selection":"NO_BET","line":2.5,"model_version":"V10","predicted_at":"2026-12-19T00:00:00Z",
      "simulation":{"simulation_count":1000,"random_seed":7,"over_probability":0.5},
      "evaluation":{"sides":[{"selection":"OVER","probability":0.5},{"selection":"UNDER","probability":0.5}]},
      "score_parameters":{"home_lambda":1.2,"away_lambda":1.0},"decision_reason":"BASELINE_HOLD"}
    db.save_prediction(p)
    db.settle("p1","push",1,1)
    pred=json.loads((tmp_path/"events/predictions/prediction:p1.json").read_text())
    settle=json.loads(next((tmp_path/"events/settlements").glob("*.json")).read_text())
    assert pred["simulation"]["runs"]==1000 and len(pred["recommendations"])==3
    assert settle["status"]=="push" and settle["home_score"]==1

    db.settle("p1","loss",99,101,note="postgame correction")
    events=list((tmp_path/"events/settlements").glob("*.json"))
    assert len(events)==2
    with db.connect() as conn:
        latest=conn.execute("SELECT status,home_score,away_score FROM settlements WHERE prediction_id='p1'").fetchone()
    assert tuple(latest)==("loss",99,101)
