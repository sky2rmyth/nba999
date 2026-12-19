from pathlib import Path
from app.titan007_parser import parse_titan007_football_analysis

def test_full_browser_captured_football_table_extracts_all_bookmakers():
    page = (Path(__file__).parent / "fixtures" / "titan007_2993909_odds_table.html").read_text(encoding="utf-8")
    p = parse_titan007_football_analysis(page, event_id="2993909",
        source_url="https://zq.titan007.com/analysis/2993909sb.htm",
        captured_at="2026-12-18T16:47:00+08:00",
        snapshot_id="titan007-football-2993909-full-table-test")
    companies = {m["source_company"] for m in p["markets"]}
    assert len(companies) == 15
    assert len(p["markets"]) == 90
    assert sum(m["market"] == "1x2" for m in p["markets"]) == 30
    assert sum(m["market"] == "asian_handicap" for m in p["markets"]) == 30
    assert sum(m["market"] == "total" for m in p["markets"]) == 30
    assert all(m["direction_verified"] is False for m in p["markets"] if m["market"] == "asian_handicap")
    # Titan007 leading-star convention on this page: home team receives the handicap.
    starred = [m for m in p["markets"] if m["market"] == "asian_handicap" and m["raw_line"].startswith("*")]
    assert starred and all(m["line"] > 0 for m in starred)
    unstarred = [m for m in p["markets"] if m["market"] == "asian_handicap" and not m["raw_line"].startswith("*")]
    assert unstarred and all(m["line"] == 0 for m in unstarred if m["raw_line"] == "平手")
    assert "historical_results_not_extracted" in p["missing_fields"]


def test_split_goal_total_and_explicit_market_movements():
    from app.titan007_parser import _line_value
    page = (Path(__file__).parent / "fixtures" / "titan007_2993909_odds_table.html").read_text(encoding="utf-8")
    p = parse_titan007_football_analysis(page, event_id="2993909",
        source_url="https://zq.titan007.com/analysis/2993909sb.htm",
        captured_at="2026-12-18T16:47:00+08:00",
        snapshot_id="titan007-football-2993909-movement-test")
    assert _line_value("2.5/3") == 2.75
    assert len(p["market_movements"]) == 45
    assert {m["market"] for m in p["market_movements"]} == {"1x2", "asian_handicap", "total"}
    assert any(m["odds"]["odds_home"]["delta"] != 0 for m in p["market_movements"] if m["market"] == "1x2")
    assert all("delta" in v for m in p["market_movements"] for v in m["odds"].values())

def test_parsed_raw_handicap_strings_survive_snapshot_validation():
    from app.page_snapshot import validate_page_snapshot
    page = (Path(__file__).parent / "fixtures" / "titan007_2993909_odds_table.html").read_text(encoding="utf-8")
    p = parse_titan007_football_analysis(page, event_id="2993909",
        source_url="https://zq.titan007.com/analysis/2993909sb.htm",
        captured_at="2026-12-18T16:47:00+08:00",
        snapshot_id="titan007-football-2993909-validation-test")
    snap = validate_page_snapshot(p)
    ah = next(m for m in snap.markets if m.market == "asian_handicap")
    assert isinstance(ah.raw_line, str)
    assert ah.raw_line.startswith("*")
