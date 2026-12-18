from app.page_snapshot import validate_page_snapshot
from app.titan007_parser import parse_titan007_cba_analysis


PAGE = """
<title>山西汾酒 VS 吉林长白山恩都里</title>
<img alt="山西汾酒"><img alt="吉林长白山恩都里">
<div>CBA 2026-12-18 星期五 19:35</div><select><option value="3" selected="true">Crow*</option></select>
<table>
<tr><td>公司</td><td></td><td>主队</td><td>让分</td><td>客队</td><td>大分</td><td>总分</td><td>小分</td><td>变化</td></tr>
<tr><td>Crow*</td><td>初</td><td>0.90</td><td>11.5</td><td>0.90</td><td>0.88</td><td>193.5</td><td>0.88</td><td></td></tr>
<tr><td>即时</td><td>0.90</td><td>15.5</td><td>0.90</td><td>0.88</td><td>194.5</td><td>0.88</td></tr>
<tr><td>澳*</td><td>初</td><td>0.82</td><td>12.5</td><td>0.84</td><td>0.89</td><td>195.5</td><td>0.77</td><td></td></tr>
<tr><td>即时</td><td>0.91</td><td>15.5</td><td>0.75</td><td>0.90</td><td>195.5</td><td>0.76</td></tr>
</table>
<table>
<tr><td>赛事</td><td>比赛时间</td><td>主队</td><td>比分</td><td>客队</td><td>胜负</td><td>分差</td><td>让分盘</td><td>盘路</td><td>总分</td><td>总分盘</td><td>盘路</td></tr>
<tr><td>CBA</td><td>2026-12-16</td><td>山西汾酒</td><td><a href="TechTxtLive.aspx?matchid=743753">105-113 [52-58]</a></td><td>天津先行者</td><td>负</td><td>-8</td><td>14.5</td><td>输</td><td>218</td><td>196.5</td><td>大</td></tr>
<tr><td>CBA</td><td>2026-12-13</td><td>山西汾酒</td><td><a href="TechTxtLive.aspx?matchid=743740">92-83 [42-50]</a></td><td>青岛</td><td>胜</td><td>9</td><td>8.5</td><td>赢</td><td>175</td><td>185.5</td><td>小</td></tr>
<tr><td>CBA</td><td>2026-12-11</td><td>南京</td><td><a href="TechTxtLive.aspx?matchid=743731">91-103 [43-44]</a></td><td>山西汾酒</td><td>胜</td><td>-12</td><td>-8.5</td><td>赢</td><td>194</td><td>197.5</td><td>小</td></tr>
</table>
"""


def test_titan007_extracts_open_and_live_lines_for_each_book():
    payload = parse_titan007_cba_analysis(
        PAGE, event_id="743765", source_url="https://nba.titan007.com/analysis/743765.htm",
        captured_at="2026-12-18T10:00:00Z",
    )
    assert payload["home_team"] == "山西汾酒"
    assert payload["away_team"] == "吉林长白山恩都里"
    assert payload["event_time"] == "2026-12-18T19:35:00+08:00"
    assert len(payload["markets"]) == 8
    crow_open = next(x for x in payload["markets"]
                     if x["source_company"] == "Crow*" and x["market"] == "spread"
                     and x["timing"] == "opening")
    crow_live = next(x for x in payload["markets"]
                     if x["source_company"] == "Crow*" and x["market"] == "spread"
                     and x["timing"] == "live")
    assert crow_open["raw_line"] == 11.5
    assert crow_open["line"] == -11.5
    assert crow_live["line"] == -15.5
    assert crow_live["home_odds"] == 1.90
    assert crow_live["source_label"].endswith("HK_ODDS")
    assert len(payload["historical_results"]) == 3
    assert payload["historical_results"][0]["source_company"] == "Crow*"
    assert crow_live["direction_verified"] is True


def test_snapshot_validator_preserves_source_and_raw_line():
    payload = parse_titan007_cba_analysis(
        PAGE, event_id="743765", source_url="https://nba.titan007.com/analysis/743765.htm"
    )
    snap = validate_page_snapshot(payload)
    assert snap.markets[0].source_company == "Crow*"
    assert snap.markets[0].raw_line == 11.5
    assert len(snap.historical_results) == 3
    assert snap.markets[0].source_row


def test_archive_page_persists_raw_snapshot_and_each_bookmaker_market(tmp_path):
    from app.archive_page import archive_titan007_cba_page
    from app.dataset_store import DatasetStore

    db = str(tmp_path / "cba-odds.sqlite")
    result = archive_titan007_cba_page(
        PAGE, event_id="743765",
        source_url="https://nba.titan007.com/analysis/743765.htm",
        database_path=db, captured_at="2026-12-18T10:00:00Z",
    )
    assert result["status"] == "ARCHIVED"
    assert result["market_observations_saved"] == 8
    assert result["direction_verified"] is True
    store = DatasetStore(db)
    rows = store.export_market_observations()
    assert len(rows) == 8
    assert {x["timing"] for x in rows} == {"opening", "live"}
    assert {x["source_company"] for x in rows} == {"Crow*", "澳*"}
    assert all(x["direction_verified"] == 1 for x in rows)
    assert store.dataset_counts()["snapshots"] == 1
    assert store.historical_result_count() == 3
    labels = store.export_historical_results()
    assert labels[0]["home_cover_result"] in {"win", "loss", "push"}
    assert labels[0]["total_result"] in {"over", "under", "push"}


def test_real_page_fixture_parses_all_books_and_historical_rows():
    from pathlib import Path

    fixture = Path(__file__).parent / "fixtures" / "titan007_cba_743765_20261218.html"
    payload = parse_titan007_cba_analysis(
        fixture.read_text(encoding="utf-8"),
        event_id="743765",
        source_url="https://nba.titan007.com/analysis/743765.htm",
        captured_at="2026-12-18T10:20:26Z",
    )
    assert payload["home_team"] == "山西汾酒"
    assert payload["away_team"] == "吉林长白山恩都里"
    assert payload["direction_audit"]["historical_ats_checks"] >= 2
    assert payload["direction_audit"]["historical_ats_matches"] >= 2
    assert all(x["direction_verified"] for x in payload["markets"] if x["market"] == "spread")
    assert len(payload["markets"]) >= 40
    assert len(payload["historical_results"]) >= 8
    assert payload["historical_results"][0]["historical_event_id"].isdigit()
    assert all(x["source_company"] == "Crow*" for x in payload["historical_results"])


def test_historical_market_labels_can_be_exported_without_claiming_odds(tmp_path):
    from app.archive_page import archive_titan007_cba_page
    from app.dataset_store import DatasetStore

    db = str(tmp_path / "cba-labels.sqlite")
    archive_titan007_cba_page(
        PAGE, event_id="743765",
        source_url="https://nba.titan007.com/analysis/743765.htm",
        database_path=db, captured_at="2026-12-18T10:00:00Z",
    )
    store = DatasetStore(db)
    spread_rows = store.export_market_training_rows("spread", source_company="Crow*")
    total_rows = store.export_market_training_rows("total", source_company="Crow*")
    assert len(spread_rows) == len(total_rows) == 3
    assert all(x["result"] in {"win", "loss", "push"} for x in spread_rows)
    assert all(x["result"] in {"over", "under", "push"} for x in total_rows)
    assert all(x["line"] is not None for x in spread_rows + total_rows)
    assert "odds" not in spread_rows[0]  # result labels/lines only, not ROI-ready prices


def test_real_page_fixture_archives_complete_bookmaker_and_historical_sample(tmp_path):
    from pathlib import Path
    from app.archive_page import archive_titan007_cba_page
    from app.dataset_store import DatasetStore

    fixture = Path(__file__).parent / "fixtures" / "titan007_cba_743765_20261218.html"
    raw = fixture.read_text(encoding="utf-8")
    db = str(tmp_path / "real-capture.sqlite")
    result = archive_titan007_cba_page(
        raw, event_id="743765",
        source_url="https://nba.titan007.com/analysis/743765.htm",
        database_path=db, captured_at="2026-12-18T10:20:26Z",
    )
    store = DatasetStore(db)
    assert result["status"] == "ARCHIVED"
    assert result["direction_verified"] is True
    assert result["market_observations_saved"] >= 40
    assert result["historical_results_saved"] >= 8
    assert store.market_observation_count() >= 40
    assert store.historical_result_count() >= 8
    assert len(store.export_market_training_rows("spread", "Crow*")) >= 8


def test_import_actual_browser_capture_json_into_cba_sqlite(tmp_path):
    import json
    from pathlib import Path
    from app.archive_page import archive_cba_snapshot_payload
    from app.dataset_store import DatasetStore

    capture = (Path(__file__).parent.parent / "data" / "page-captures" /
               "2026-12-18" / "cba-743765-110846.json")
    payload = json.loads(capture.read_text(encoding="utf-8"))
    db = str(tmp_path / "captured-page.sqlite")
    result = archive_cba_snapshot_payload(payload, database_path=db)
    store = DatasetStore(db)
    assert result["status"] == "ARCHIVED"
    assert result["event_id"] == "743765"
    assert result["market_observations_saved"] == 44
    assert result["historical_results_saved"] == 10
    assert result["direction_verified"] is True
    assert store.market_observation_count() == 44
    assert store.historical_result_count() == 10
