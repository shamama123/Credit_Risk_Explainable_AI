import numpy as np
import pytest

from src.rating import BOUNDS, GRADES, break_even_pd, grade, margin_for_cutoff, profit


def test_break_even_matches_the_problem_statement():
    assert break_even_pd(0.03, 0.45) == pytest.approx(0.0909, abs=1e-4)


def test_margin_for_cutoff_inverts_break_even():
    for m in (0.02, 0.05, 0.1):
        assert margin_for_cutoff(break_even_pd(m, 0.45), 0.45) == pytest.approx(m)


def test_grades_cover_every_pd_in_order():
    pds = np.array([0.0, 0.059, 0.06, 0.2, 0.349, 0.35, 0.999])
    g = grade(pds)
    assert list(g) == ["A", "A", "B", "E", "F", "G", "G"]
    assert len(GRADES) == len(BOUNDS) - 1


def test_profit_counts_only_approved_loans():
    y = np.array([0, 1, 0])
    amount = np.array([1000.0, 1000.0, 1000.0])
    approve = np.array([True, True, False])
    assert profit(approve, y, amount, margin=0.1, lgd=0.5) == pytest.approx(150 - 500)
