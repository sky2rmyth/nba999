import json
from pathlib import Path
from app.dataset_store import DatasetStore

def test_store_emits_prediction_and_settlement_events(tmp_path):
    db=DatasetStore(tmp_path/"nba.sqlite")
    db.save_snapshot({"snapshot_id":"s1","sport":"nba","competition":"NBA","event_id":"e1",
      "event_time":"2026-12-20T00:00:00Z","captured_at":"2026-12-19T00:00:00Z",
      "home_team":"A","away_team":"B","markets":[]})
    p={"prediction_id":"p1","snapshot_id":"s1","sport":"nba","model_name":"NBA-V10",
      "model_version":"V10","market":"total","selection":"NO_BET","line":220.5,
      "decision":"NO_BET","simulation_runs":1000,"random_seed":7,
      "simulation":{"simulation_count":1000,"random_seed":7,"over_probability":0.5},
      "two_sided_evaluation":{"sides":[{"selection":"OVER","probability":0.5},{"selection":"UNDER","probability":0.5}]},
      "score_parameters":{"home_mean":110,"away_mean":108}}
    db.save_prediction(p)
    db.settle("p1","win",112,108)
    pred=json.loads((tmp_path/"events/predictions/prediction_p1.json").read_text())
    settle=json.loads(next((tmp_path/"events/settlements").glob("*.json")).read_text())
    assert pred["simulation"]["runs"]==1000 and len(pred["recommendations"])==3
    assert settle["status"]=="win" and settle["home_score"]==112

    db.settle("p1","loss",99,101,note="postgame correction")
    events=list((tmp_path/"events/settlements").glob("*.json"))
    assert len(events)==2
    with db.connect() as conn:
        latest=conn.execute("SELECT status,home_score,away_score FROM settlements WHERE prediction_id='p1'").fetchone()
    assert tuple(latest)==("loss",99,101)

# CI rerun after NBA settlement projection correction.
