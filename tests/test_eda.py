import numpy as np
import pytest

from src.eda import wilson_interval


def test_wilson_contains_rate_and_stays_in_bounds():
    low, high = wilson_interval([0, 6, 50], [10, 78, 100])
    assert np.all(low >= 0) and np.all(high <= 1)
    assert low[1] < 6 / 78 < high[1]


def test_wilson_known_value():
    low, high = wilson_interval([50], [100])
    assert low[0] == pytest.approx(0.4038, abs=1e-4)
    assert high[0] == pytest.approx(0.5962, abs=1e-4)


def test_wilson_narrows_with_more_loans():
    low_small, high_small = wilson_interval([6], [78])
    low_big, high_big = wilson_interval([600], [7800])
    assert (high_big - low_big)[0] < (high_small - low_small)[0]
