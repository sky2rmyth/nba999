import numpy as np
import pytest

from app.market_simulation import _settlement_fractions, split_quarter_line
from app.decision import evaluate_two_sides


def test_quarter_line_splits_into_adjacent_half_lines():
    assert split_quarter_line(-4.75) == (-5.0, -4.5)
    assert split_quarter_line(2.25) == (2.0, 2.5)
    assert split_quarter_line(3.5) == (3.5,)


def test_over_quarter_line_half_win_and_half_push():
    # Total 101 against O100.75: half stake wins at 100.5, half pushes at 101.
    win, push, loss = _settlement_fractions(np.array([101.0]), 100.75, over=True)
    assert (win, push, loss) == (0.5, 0.5, 0.0)


def test_under_quarter_line_half_loss_and_half_push():
    # Total 101 against U101.25: half stake pushes at 101, half loses at 101.5.
    win, push, loss = _settlement_fractions(np.array([101.0]), 101.25, over=False)
    assert (win, push, loss) == (0.5, 0.5, 0.0)  # Under wins at both split lines.


def test_quarter_line_expected_value_uses_stake_weighted_probabilities():
    # One outcome: half win, half push. EV at 2.00 is +0.5 units per unit staked.
    result = evaluate_two_sides(0.5, 0.0, 2.0, 2.0, min_edge=0, min_ev=0)
    home = result["sides"][0]
    assert home["expected_value"] == pytest.approx(0.5)
