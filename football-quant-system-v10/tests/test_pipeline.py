from app.pipeline import run_football_prediction


def hist():
    rows=[]
    for day in range(1,9):
        rows.append({"sport":"football","competition_id":"ENG_PL","event_id":f"hist-{day}",
          "event_time":f"2026-12-{day:02d}T12:00:00+08:00",
          "home_team":"Arsenal","away_team":"Chelsea",
          "home_score":2 if day%2 else 1,"away_score":1 if day%2 else 0})
    return rows


def page():
    return {"snapshot_id":"snap-foot-1","sport":"football","competition":"EPL","competition_code":"ENG_PL","season":"2026-27","stage":"league",
      "event_id":"future-game","event_time":"2026-12-09T20:00:00+08:00",
      "home_team":"Arsenal","away_team":"Chelsea","markets":[
        {"market":"1x2","odds_home":2.2,"odds_draw":3.2,"odds_away":3.4},
        {"market":"total","line":2.5,"odds_over":1.9,"odds_under":1.9},
        {"market":"asian_handicap","line":-.5,"direction_verified":False,
         "odds_home":1.9,"odds_away":1.9}]}


def test_football_pipeline_fits_prehistory_simulates_and_archives(tmp_path):
    result=run_football_prediction(page(),hist(),database_path=str(tmp_path/"football.sqlite"),
                                  min_team_games=5,n_simulations=10000)
    assert result["historical_fit"]["game_count"]==8
    assert result["historical_fit"]["excluded_future_games"]==0
    assert result["archive_counts"]=={"snapshots":1,"predictions":3,"settlements":0}
    assert result["results"][0]["status"]=="DIRECTIONAL_LEAN_ONLY"
    assert result["results"][1]["status"]=="DIRECTIONAL_LEAN_ONLY"
    assert result["results"][0]["selection"] in {"HOME", "DRAW", "AWAY"}
    assert result["results"][1]["selection"] in {"OVER", "UNDER"}
    assert result["results"][0]["diagnostic_candidate"] in {"HOME", "DRAW", "AWAY"}
    assert result["results"][1]["diagnostic_candidate"] in {"OVER", "UNDER"}
    assert result["status"]=="DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING"
    assert result["winner_prediction"]["selection"] in {"HOME", "DRAW", "AWAY"}
    assert 0.0 <= result["winner_prediction"]["probability"] <= 1.0
    assert result["results"][2]["status"]=="DIRECTIONAL_LEAN_ONLY"
    assert result["results"][2]["diagnostic_candidate"] in {"HOME", "AWAY"}
    assert result["results"][2]["direction_verified"] is False
    assert "PROVISIONAL_ONLY" in result["results"][2]["reason"]


def test_football_pipeline_excludes_future_games(tmp_path):
    rows=hist()
    rows.append({"sport":"football","competition_id":"ENG_PL","event_id":"future-row",
      "event_time":"2026-12-10T12:00:00+08:00","home_team":"Arsenal","away_team":"Chelsea",
      "home_score":9,"away_score":0})
    result=run_football_prediction(page(),rows,database_path=str(tmp_path/"future.sqlite"),
                                  min_team_games=5,n_simulations=10000)
    assert result["historical_fit"]["excluded_future_games"]==1



def test_unknown_competition_is_archived_and_held(tmp_path):
    payload=page()
    payload["competition"]="Unknown Invitational"
    payload.pop("competition_code",None)
    result=run_football_prediction(payload,hist(),database_path=str(tmp_path/"unknown.sqlite"),
                                  min_team_games=5,n_simulations=10000)
    assert result["status"]=="HOLD"
    assert result["model_route"]["status"]=="HOLD"
    assert result["archive_counts"]["snapshots"]==1
    assert result["archive_counts"]["predictions"]==0


def test_pipeline_never_borrows_another_leagues_history(tmp_path):
    rows=hist()
    for row in rows:
        row["competition_id"]="ESP_LALIGA"
    result=run_football_prediction(page(),rows,database_path=str(tmp_path/"wrong-league.sqlite"),
                                  min_team_games=5,n_simulations=10000)
    assert result["status"]=="HOLD"
    assert result["archive_counts"]["predictions"]==0


def test_football_pipeline_adds_diagnostic_1x2_when_page_has_no_odds(tmp_path):
    payload = page()
    payload["markets"] = [m for m in payload["markets"] if m["market"] != "1x2"]
    result = run_football_prediction(payload, hist(),
        database_path=str(tmp_path / "no-1x2.sqlite"), min_team_games=5, n_simulations=10000)
    assert result["winner_prediction"]["selection"] in {"HOME", "DRAW", "AWAY"}
    assert result["winner_prediction"]["status"] == "DIRECTIONAL_LEAN_ONLY_NO_1X2_ODDS"
    assert any(x["market"] == "1x2" and x["status"] == "DIRECTIONAL_LEAN_ONLY"
               for x in result["results"])
    assert result["archive_counts"]["predictions"] == 3

def test_football_entrypoint_persists_model_version_training_audit_and_predictions(tmp_path):
    import json
    import sqlite3
    database=tmp_path/"football-v11-audit.sqlite"
    result=run_football_prediction(
        page(),hist(),database_path=str(database),min_team_games=5,
        n_simulations=10_000,model_version="FOOTBALL-V10.2-AUDIT-TEST",
        code_commit="test-commit-football",
    )
    assert result["model_version"]=="FOOTBALL-V10.2-AUDIT-TEST"
    with sqlite3.connect(database) as db:
        rows=db.execute(
            "SELECT model_version,market,prediction_json FROM predictions ORDER BY market"
        ).fetchall()
    assert len(rows)==3
    for version,market,raw in rows:
        payload=json.loads(raw)
        assert version=="FOOTBALL-V10.2-AUDIT-TEST"
        assert payload["model_version"]==version
        assert payload["code_commit"]=="test-commit-football"
        assert payload["market"]==market
        assert payload["selection"] in {"HOME","DRAW","AWAY","OVER","UNDER"}
        assert payload["diagnostic_candidate"]==payload["selection"]
        assert payload["model_audit"]["historical_game_count"]==8
        assert payload["model_audit"]["excluded_future_games"]==0
        assert payload["model_audit"]["competition_id"]=="ENG_PL"
        assert payload["simulation"]["simulation_count"]==10_000
