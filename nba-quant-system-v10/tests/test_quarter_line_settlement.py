import numpy as np
import pytest

from app.market_simulation import _stake_fractions, split_quarter_line


def test_quarter_line_split():
    assert split_quarter_line(-4.75) == (-5.0, -4.5)
    assert split_quarter_line(2.25) == (2.0, 2.5)
    assert split_quarter_line(3.5) == (3.5,)


def test_over_quarter_line_half_win_half_push():
    assert _stake_fractions(np.array([101.0]), 100.75, over=True) == (0.5, 0.5, 0.0)


def test_under_quarter_line_half_loss_half_push():
    assert _stake_fractions(np.array([101.0]), 100.75, over=False) == (0.0, 0.5, 0.5)


def test_reject_invalid_quarter_increment():
    with pytest.raises(ValueError):
        split_quarter_line(1.125)
