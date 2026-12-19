from app.archive_page import archive_titan007_nba_page
from app.dataset_store import DatasetStore
from app.titan007_parser import parse_titan007_nba_analysis


PAGE = """
<img alt="Boston Celtics"><img alt="Miami Heat">
<div>NBA 2026-12-19 星期六 08:30</div>
<select><option value="3" selected="true">Crow*</option></select>
<table>
<tr><td>公司</td><td></td><td>主队</td><td>让分</td><td>客队</td><td>大分</td><td>总分</td><td>小分</td><td>变化</td></tr>
<tr><td>Crow*</td><td>初</td><td>0.90</td><td>4.5</td><td>0.90</td><td>0.91</td><td>220.5</td><td>0.89</td></tr>
<tr><td>即时</td><td>0.88</td><td>5.5</td><td>0.92</td><td>0.90</td><td>221.5</td><td>0.90</td></tr>
</table>
<table>
<tr><td>赛事</td><td>比赛时间</td><td>主队</td><td>比分(半场)</td><td>客队</td><td>胜负</td><td>分差</td><td>让分盘</td><td>盘路</td><td>总分</td><td>总分盘</td><td>盘路</td></tr>
<tr><td>NBA</td><td>2026-12-15</td><td>Boston Celtics</td><td><a href="TechTxtLive.aspx?matchid=900001">110-100</a></td><td>Orlando Magic</td><td>胜</td><td>10</td><td>8.5</td><td>赢</td><td>210</td><td>215.5</td><td>小</td></tr>
<tr><td>NBA</td><td>2026-12-13</td><td>Miami Heat</td><td><a href="TechTxtLive.aspx?matchid=900002">98-105</a></td><td>Boston Celtics</td><td>负</td><td>-7</td><td>-4.5</td><td>赢</td><td>203</td><td>209.5</td><td>小</td></tr>
</table>
"""


def test_nba_parser_extracts_and_normalizes_titan007_markets():
    payload = parse_titan007_nba_analysis(
        PAGE, event_id="900100", source_url="https://nba.titan007.com/analysis/900100.htm",
        captured_at="2026-12-18T12:00:00Z",
    )
    assert payload["sport"] == "nba"
    assert payload["home_team"] == "Boston Celtics"
    assert payload["away_team"] == "Miami Heat"
    assert payload["event_time"] == "2026-12-19T08:30:00+08:00"
    assert len(payload["markets"]) == 4
    assert payload["markets"][0]["line"] == -4.5
    assert payload["markets"][0]["home_odds"] == 1.90
    assert payload["direction_audit"]["historical_ats_checks"] == 2
    assert payload["direction_audit"]["historical_ats_matches"] == 2
    assert len(payload["historical_results"]) == 2


def test_nba_archive_persists_bookmaker_observations_and_results(tmp_path):
    db = str(tmp_path / "nba-odds.sqlite")
    result = archive_titan007_nba_page(
        PAGE, event_id="900100", source_url="https://nba.titan007.com/analysis/900100.htm",
        database_path=db, captured_at="2026-12-18T12:00:00Z",
    )
    store = DatasetStore(db)
    assert result["status"] == "ARCHIVED"
    assert result["market_observations_saved"] == 4
    assert result["historical_results_saved"] == 2
    assert store.market_observation_count() == 4
    assert store.historical_result_count() == 2
    assert len(store.export_market_training_rows("spread", "Crow*")) == 2
