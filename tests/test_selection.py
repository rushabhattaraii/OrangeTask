import numpy as np
import pytest

from replyrank.selection import best_of_n, selection_curve


def test_best_of_n_uses_only_first_n(small_candidates):
    reward = small_candidates["cand"].to_numpy(float)  # later candidates score higher
    picks = best_of_n(small_candidates, reward, 2)
    assert picks["cand"].tolist() == [1, 1, 1]


def test_ties_go_to_earlier_candidate(small_candidates):
    picks = best_of_n(small_candidates, np.zeros(len(small_candidates)), 4)
    assert picks["cand"].tolist() == [0, 0, 0]


def test_too_few_candidates_raises(small_candidates):
    with pytest.raises(ValueError):
        best_of_n(small_candidates, np.zeros(len(small_candidates)), 8)


def test_curve_is_nested(small_candidates, rng):
    reward = rng.normal(size=len(small_candidates))
    curve = selection_curve(small_candidates, reward, ns=(1, 2, 4))
    assert (curve[4]["reward"].to_numpy() >= curve[2]["reward"].to_numpy()).all()
    assert (curve[2]["reward"].to_numpy() >= curve[1]["reward"].to_numpy()).all()
