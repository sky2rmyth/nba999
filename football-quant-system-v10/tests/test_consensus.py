from app.consensus import aggregate_market_consensus


def test_consensus_only_combines_same_market_line_and_timing():
    rows=[
      {"market":"total","line":2.5,"timing":"live","odds_over":1.9,"odds_under":1.9},
      {"market":"total","line":2.5,"timing":"live","odds_over":2.0,"odds_under":1.8},
      {"market":"total","line":3.0,"timing":"live","odds_over":1.9,"odds_under":1.9},
    ]
    result=aggregate_market_consensus(rows)
    same=[x for x in result if x["line"]==2.5][0]
    other=[x for x in result if x["line"]==3.0][0]
    assert same["bookmaker_count"]==2 and same["status"]=="CONSENSUS"
    assert other["status"]=="INSUFFICIENT_BOOKS"


def test_consensus_supports_three_way_market():
    rows=[
      {"market":"1x2","line":None,"odds_home":2.1,"odds_draw":3.2,"odds_away":3.5},
      {"market":"1x2","line":None,"odds_home":2.2,"odds_draw":3.1,"odds_away":3.4},
    ]
    result=aggregate_market_consensus(rows)[0]
    assert len(result["fair_probabilities"])==3
    assert sum(result["fair_probabilities"])==pytest.approx(1)


import pytest
