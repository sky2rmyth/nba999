from app.feedback_learning import build_report, settle

def test_quarter_line_half_loss():
    assert settle("asian_handicap","AWAY",-1.75,{"home":2,"away":0})=="half_loss"

def test_report_shadow_only_and_no_leakage():
    r=build_report("2026-12-18")
    assert r["candidate"]["status"]=="SHADOW_ONLY_NOT_PROMOTED"
    assert r["production_probability_eligible_rows"]==0
    assert r["leakage_controls"]["production_models_modified"] is False
    assert r["unique_event_market_rows"]>0

def test_missing_line_cannot_be_settled():
    assert settle("spread","AWAY",None,{"home":98,"away":92}) is None

def test_moneyline_feedback_is_settled():
    assert settle("moneyline","HOME",None,{"home":144,"away":129})=="win"
