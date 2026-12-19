from app.train_history import load_analysis_feedback_pool


def test_yesterday_analysis_pool_is_loaded_but_not_misused_as_market_calibration():
    result = load_analysis_feedback_pool()
    assert result["record_count"] == 5
    assert result["result_known_count"] == 4
    assert result["production_calibration_eligible_count"] == 0
    assert result["malformed_lines"] == 0


def test_error_audit_pool_reads_new_dated_files(tmp_path, monkeypatch):
    from app.train_history import load_error_analysis_pool
    import app.train_history as training

    monkeypatch.setattr(training, "DATA_DIR", tmp_path)
    folder = tmp_path / "training"
    folder.mkdir()
    (folder / "error-analysis-2026-12-19.jsonl").write_text(
        '{"sport":"nba","date":"2026-12-19","event":"Test fixture","market":"spread","pick":"HOME","root_cause":"undetermined"}\\n',
        encoding="utf-8",
    )
    report = load_error_analysis_pool()
    assert report["record_count"] == 1
    assert report["market_counts"] == {"spread": 1}
    assert report["files"] == ["error-analysis-2026-12-19.jsonl"]
