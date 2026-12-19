import pandas as pd
from app.validate_global_results import validate_frame

def row(**kw):
    base={
      "source_id":"schochastics_football_data","source_row_id":"17","date":"2020-01-01",
      "competition":"england","competition_level":"national","competition_continent":"Europe",
      "home_team":"Home FC","away_team":"Away FC","home_team_id":"h1","away_team_id":"a1",
      "home_goals":2,"away_goals":1,"full_time":"F","source_license":"ODC-By",
      "source_url":"https://example.org","competition_id":None,"season":None,"round":None,
      "country":None,"ht_home_goals":None,"ht_away_goals":None,"pen_home":None,"pen_away":None,
      "upstream_source":None,"upstream_source_url":None,"upstream_licence":None,
    }
    base.update(kw)
    return base

def test_regulation_result_is_explicitly_eligible():
    out=validate_frame(pd.DataFrame([row()]))
    assert out.iloc[0].quality_status=="ACCEPTED"
    assert out.iloc[0].result_scope=="REGULATION_90"
    assert out.iloc[0].home_team_id=="schochastics_football_data:h1"

def test_extra_time_and_penalties_are_not_90_minute_labels():
    rows=[row(full_time="E"),row(source_row_id="18",full_time="P")]
    out=validate_frame(pd.DataFrame(rows))
    assert list(out.result_scope)==["EXTRA_TIME","PENALTY_SHOOTOUT"]

def test_missing_competition_and_team_are_quarantined():
    out=validate_frame(pd.DataFrame([row(competition=None),row(source_row_id="18",home_team="")]))
    assert (out.quality_status=="QUARANTINE").all()

def test_wfd_keeps_provider_competition_and_penalty_fields():
    r=row(source_id="world_football_database",competition_id="comp--england--premier-league",
          competition_name="Premier League",competition="Premier League",season="2020-21",
          round="Round 1",home_team_id=None,away_team_id=None,full_time=None,
          pen_home=5,pen_away=4,source_row_id="WFD-1")
    out=validate_frame(pd.DataFrame([r]))
    assert out.iloc[0].competition_id=="WFD:comp england premier league"
    assert out.iloc[0].result_scope=="PENALTY_SHOOTOUT"
