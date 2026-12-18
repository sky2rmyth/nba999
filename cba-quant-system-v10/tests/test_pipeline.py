import pytest

from app.pipeline import run_cba_prediction
from app.score_model import TeamProfile


def profiles():
    return {
        "广东": TeamProfile("广东", 94, 112, 105, 20, 20, 20),
        "浙江": TeamProfile("浙江", 96, 110, 108, 20, 20, 20),
    }


def snapshot():
    return {
        "snapshot_id": "cba-pipeline-snap-1", "sport": "cba",
        "competition": "CBA", "event_id": "cba-pipeline-game-1",
        "event_time": "2026-12-20T19:35:00+08:00",
        "home_team": "广东", "away_team": "浙江",
        "markets": [
            {"market": "spread", "line": -4.5, "direction_verified": True,
             "home_odds": 1.91, "away_odds": 1.91, "timing": "live"},
            {"market": "total", "line": 190.5, "over_odds": 1.90,
             "under_odds": 1.92, "timing": "live"},
        ],
    }


def test_pipeline_archives_snapshot_and_both_market_evaluations(tmp_path):
    result = run_cba_prediction(
        snapshot(), profiles(), league_pace=93, league_offensive_rating=108,
        home_court_points=3, database_path=str(tmp_path / "cba.sqlite"),
        n_simulations=10_000, raw_page_content="raw CBA page",
    )
    assert result["archive_counts"] == {"snapshots": 1, "predictions": 2, "settlements": 0}
    assert [x["market"] for x in result["results"]] == ["spread", "total"]
    assert all(x["status"] == "SAVED" for x in result["results"])
    assert all(x["selection"] in {"HOME", "AWAY", "OVER", "UNDER", "NO_BET"}
               for x in result["results"])


def test_pipeline_refuses_missing_team_profile(tmp_path):
    with pytest.raises(ValueError, match="missing CBA TeamProfile"):
        run_cba_prediction(
            snapshot(), {"广东": profiles()["广东"]},
            league_pace=93, league_offensive_rating=108, home_court_points=3,
            database_path=str(tmp_path / "cba.sqlite"), n_simulations=10_000,
        )


def test_unverified_handicap_is_skipped_not_guessed(tmp_path):
    data = snapshot()
    data["markets"][0]["direction_verified"] = False
    result = run_cba_prediction(
        data, profiles(), league_pace=93, league_offensive_rating=108,
        home_court_points=3, database_path=str(tmp_path / "cba.sqlite"),
        n_simulations=10_000,
    )
    spread = result["results"][0]
    assert spread["status"] == "SKIPPED"
    assert "not verified" in spread["reason"]
    assert result["archive_counts"]["predictions"] == 1
