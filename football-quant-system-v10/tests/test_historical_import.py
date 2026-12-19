import csv
import pytest
from app.historical_import import import_csv, dataset_counts

def write_csv(path, fields, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def test_import_matches_and_dedupe(tmp_path):
    p=tmp_path/"matches.csv"; db=tmp_path/"data.sqlite"
    fields=["source_id","competition_id","event_id","event_time","home_team","away_team","home_score","away_score","season"]
    row={"source_id":"licensed-demo","competition_id":"ENG_PL","event_id":"e1","event_time":"2025-01-01T15:00:00Z",
         "home_team":"A","away_team":"B","home_score":"2","away_score":"1","season":"2024/25"}
    write_csv(p,fields,[row,row])
    out=import_csv(str(p),str(db),dataset_kind="matches",ml_authorized=True,expected_source_id="licensed-demo",license_reference="https://footiqo.com/dataset-licence/")
    assert out["rows_seen"]==2 and out["rows_imported"]==1
    assert dataset_counts(str(db))["historical_matches"]==1

def test_license_gate(tmp_path):
    p=tmp_path/"matches.csv"; p.write_text("x\\n",encoding="utf-8")
    with pytest.raises(PermissionError):
        import_csv(str(p),str(tmp_path/"db.sqlite"),dataset_kind="matches",ml_authorized=False,expected_source_id="x",license_reference="https://example.test/licence")

def test_odds_reject_inplay(tmp_path):
    p=tmp_path/"odds.csv"; db=tmp_path/"data.sqlite"
    fields=["source_id","competition_id","event_id","event_time","bookmaker","market","selection","odds_decimal","quote_time","phase"]
    rows=[{"source_id":"licensed-demo","competition_id":"ENG_PL","event_id":"e1","event_time":"2025-01-01T15:00:00Z","bookmaker":"Book","market":"asian_handicap",
      "selection":"HOME","odds_decimal":"1.95","quote_time":"2025-01-01T14:00:00Z","phase":"in_play"}]
    write_csv(p,fields,rows)
    out=import_csv(str(p),str(db),dataset_kind="odds",ml_authorized=True,expected_source_id="licensed-demo",license_reference="https://footiqo.com/dataset-licence/")
    assert out["rows_imported"]==0 and out["rows_rejected"]==1
