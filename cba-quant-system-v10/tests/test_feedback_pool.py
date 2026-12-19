from app.train_history import load_analysis_feedback_pool


def test_yesterday_analysis_pool_is_loaded_but_not_misused_as_market_calibration():
    result = load_analysis_feedback_pool()
    assert result["record_count"] == 6
    assert result["result_known_count"] == 2
    assert result["production_calibration_eligible_count"] == 0
    assert result["malformed_lines"] == 0
