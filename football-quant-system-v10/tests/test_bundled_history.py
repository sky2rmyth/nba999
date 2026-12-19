import csv
from app.bundled_history import load_bundled_history


def test_bundled_history_is_competition_scoped_and_excludes_target_date(tmp_path):
    path=tmp_path/"openfootball-results-test.csv"
    fields=["source_id","competition_id","event_id","event_time","home_team","away_team","home_score","away_score"]
    rows=[
      ["openfootball_football_json_cc0","ENG_PL","old","2024-08-01T00:00:00+00:00","A","B",1,0],
      ["openfootball_football_json_cc0","ENG_PL","same-day","2024-08-02T00:00:00+00:00","C","D",2,0],
      ["openfootball_football_json_cc0","ESP_LALIGA","other-league","2024-08-01T00:00:00+00:00","E","F",1,1],
    ]
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
    loaded=load_bundled_history("ENG_PL","2024-08-02T20:00:00+08:00",str(tmp_path))
    assert [x["event_id"] for x in loaded]==["old"]
