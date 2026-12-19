from app.train_model import load_analysis_feedback_pool


def test_yesterday_analysis_pool_is_loaded_but_not_misused_as_market_calibration():
    result = load_analysis_feedback_pool()
    assert result["record_count"] == 4
    assert result["result_known_count"] == 4
    assert result["production_calibration_eligible_count"] == 0
    assert result["malformed_lines"] == 0



def test_error_audit_pool_reads_new_dated_files(tmp_path, monkeypatch):
    import app.train_model as training

    monkeypatch.setattr(training, "DATA_DIR", tmp_path)
    folder = tmp_path / "training"
    folder.mkdir()
    (folder / "error-analysis-2026-12-19.jsonl").write_text(
        '{"sport":"football","date":"2026-12-19","event":"Test fixture","market":"spread","pick":"HOME","root_cause":"undetermined"}',
        encoding="utf-8",
    )
    report = training.load_error_analysis_pool()
    assert report["record_count"] == 1
    assert report["market_counts"] == {"spread": 1}
    assert report["files"] == ["error-analysis-2026-12-19.jsonl"]

def test_verified_settlement_ledger_is_ingested_for_postgame_audit(tmp_path, monkeypatch):
    import app.train_model as training
    monkeypatch.setattr(training, "DATA_DIR", tmp_path)
    folder = tmp_path / "history"
    folder.mkdir()
    (folder / "settlement-ledger.jsonl").write_text(
        '{"sport":"football","prediction_id":"p1","market":"total","selection":"UNDER",'
        '"line":2.5,"status":"win","home_score":1,"away_score":1,'
        '"source_url":"https://example.org/final","verified_at":"2026-12-19T00:00:00Z",'
        '"probability":0.57,"production_calibration_eligible":false}\n',
        encoding="utf-8",
    )
    report = training.load_settlement_ledger()
    assert report["event_count"] == 1
    assert report["unique_prediction_count"] == 1
    assert report["market_counts"] == {"total": 1}
    assert report["status_counts"] == {"win": 1}
    assert report["probability_observation_count"] == 1
    assert report["production_calibration_eligible_count"] == 0
    assert report["diagnostic_only_count"] == 1
