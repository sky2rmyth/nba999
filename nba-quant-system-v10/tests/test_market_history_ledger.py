import tempfile
from pathlib import Path
import pytest
from scripts.import_capture_to_ledger import import_capture

def sample():
    return {"snapshot_id":"nba-s1","sport":"nba","competition":"NBA","event_id":"nba-e1",
      "event_time":"2026-12-19T08:30:00+08:00","captured_at":"2026-12-18T12:00:00Z",
      "home_team":"Boston Celtics","away_team":"Miami Heat",
      "markets":[{"source_company":"Crow*","market":"spread","period":"full_game","timing":"opening",
        "raw_line":4.5,"line":-4.5,"home_odds":1.9,"away_odds":1.9,"direction_verified":True}],
      "historical_results":[{"historical_event_id":"h1","home_score":110,"away_score":100,"source_company":"Crow*"}]}

def test_nba_ledger_idempotent_and_separate(tmp_path):
    p=sample()
    first=import_capture(p,Path(tmp_path)); second=import_capture(p,Path(tmp_path))
    assert first=={"snapshots_added":1,"observations_added":1,"historical_results_added":1}
    assert second=={"snapshots_added":0,"observations_added":0,"historical_results_added":0}
    assert len((Path(tmp_path)/"market-history"/"observations.jsonl").read_text().splitlines())==1

def test_nba_ledger_rejects_cba(tmp_path):
    p=sample(); p["sport"]="cba"
    with pytest.raises(ValueError): import_capture(p,Path(tmp_path))
