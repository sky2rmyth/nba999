import pytest
from app.train_model import metric_record


def test_binary_brier_score_is_not_double_counted():
    assert metric_record(0.7, 1)["brier"] == pytest.approx(0.09)
    assert metric_record(0.2, 0)["brier"] == pytest.approx(0.04)


def test_multiclass_brier_uses_all_outcomes():
    assert metric_record([0.7, 0.2, 0.1], 0, multiclass=True)["brier"] == pytest.approx(0.14)
