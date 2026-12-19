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

def test_verified_quarter_line_regression_is_kept_as_recomputed_label():
    r=build_report("2026-12-18")
    row=next(x for x in r["rows"] if x["event_id"]=="3018905" and x["market"]=="asian_handicap")
    assert row["recorded_settlement"]=="loss"
    assert row["recomputed_settlement"]=="half_loss"
    assert row["recorded_settlement_mismatch"] is True
    assert row["shadow_direction_eligible"] is True
