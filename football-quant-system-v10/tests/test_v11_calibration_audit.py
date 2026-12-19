from datetime import datetime, timedelta, timezone
import math

import pytest

from app.v11_calibration_audit import audit_market


def sample_rows(n=400):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        p = 0.25 + (i % 50) / 100
        rows.append({
            "event_id": f"event-{i}",
            "event_time": (start + timedelta(days=i)).isoformat(),
            "market": "moneyline",
            "probability": p,
            "market_probability": p,
            "outcome": int((i * 7) % 11 < 6),
            "odds": 2.0,
        })
    return rows


def test_walk_forward_calibration_keeps_later_holdout():
    result = audit_market(sample_rows())
    assert result["status"] == "RESEARCH_ONLY_NOT_PROMOTED"
    assert result["train_count"] == 280
    assert result["test_count"] == 120
    assert result["test_metrics"]["raw_model"]["n"] == 120
    assert result["test_metrics"]["platt_calibrated"]["n"] == 120
    assert result["test_metrics"]["no_vig_market"]["n"] == 120
    assert len(result["test_metrics"]["platt_minus_market_brier_event_bootstrap_95_ci"]) == 2
    assert len(result["test_metrics"]["flat_stake_roi_event_bootstrap_95_ci"]) == 2
    assert "calibrated_ev_filter" in result["test_metrics"]


def test_insufficient_cba_like_sample_is_not_calibrated():
    result = audit_market(sample_rows(20))
    assert result["status"] == "NOT_CALIBRATED_INSUFFICIENT_SAMPLE"


def test_duplicate_event_market_is_rejected():
    rows = sample_rows(120)
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="duplicate event-market"):
        audit_market(rows)


def test_future_timestamp_must_be_timezone_aware():
    rows = sample_rows(120)
    rows[0]["event_time"] = "2025-01-01T00:00:00"
    with pytest.raises(ValueError, match="timezone"):
        audit_market(rows)
