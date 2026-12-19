import json
from pathlib import Path
import pytest
from scripts.import_capture_to_ledger import import_capture

def test_capture_import_is_idempotent_and_keeps_company_market_rows(tmp_path):
    capture={"sport":"football","snapshot_id":"f-s1","event_id":"f-e1","event_time":"2026-12-19T01:30:00+08:00","captured_at":"2026-12-18T16:47:00+08:00","home_team":"Home","away_team":"Away","competition":"Serie A",
      "markets":[{"source_company":"Crow*","market":"1x2","period":"full_match","timing":"opening","line":None,"odds_home":2.1,"odds_draw":3.2,"odds_away":3.3,"source_row":["Crow*","初"]},
      {"source_company":"Crow*","market":"asian_handicap","period":"full_match","timing":"opening","line":-0.25,"raw_line":"*平/半","odds_home":1.9,"odds_away":1.9,"source_row":["Crow*","初"]}]}
    a=import_capture(capture,Path(tmp_path));b=import_capture(capture,Path(tmp_path))
    assert a=={"snapshots_added":1,"observations_added":2,"historical_results_added":0}
    assert b=={"snapshots_added":0,"observations_added":0,"historical_results_added":0}
    rows=(Path(tmp_path)/"market-history"/"observations.jsonl").read_text().splitlines()
    assert len(rows)==2 and {json.loads(x)["market"] for x in rows}=={"1x2","asian_handicap"}

def test_capture_rejects_other_sport(tmp_path):
    with pytest.raises(ValueError): import_capture({"sport":"nba"},Path(tmp_path))
