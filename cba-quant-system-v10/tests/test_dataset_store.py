import tempfile
from pathlib import Path
import pytest
from app.dataset_store import DatasetStore


def snap():
    return {"snapshot_id":"s1","sport":"cba","competition":"CBA","event_id":"g1",
            "event_time":"2026-12-20T19:35:00+08:00","captured_at":"2026-12-20T10:00:00Z",
            "home_team":"广东","away_team":"浙江","markets":[],"missing_fields":[]}


def test_cba_store_append_and_export():
    with tempfile.TemporaryDirectory() as d:
        store=DatasetStore(Path(d)/"cba.sqlite")
        store.save_snapshot(snap(),"<html>odds</html>")
        p={"prediction_id":"p1","snapshot_id":"s1","sport":"cba","model_name":"CBA-V10",
           "model_version":"10.0","market":"total","selection":"over","line":185.5,
           "decision":"NO_BET","simulation_runs":50000,"random_seed":11}
        store.save_prediction(p)
        store.settle("p1","win",96,90)
        out=Path(d)/"train.jsonl"
        assert store.export_jsonl(out)==1
        assert '"status":"win"' in out.read_text()
        assert store.dataset_counts()=={"snapshots":1,"predictions":1,"settlements":1}


def test_rejects_non_cba_data():
    with tempfile.TemporaryDirectory() as d:
        store=DatasetStore(Path(d)/"cba.sqlite")
        bad=dict(snap(),sport="nba")
        with pytest.raises(ValueError):
            store.save_snapshot(bad)
