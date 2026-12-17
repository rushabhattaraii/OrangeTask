import numpy as np
import pandas as pd

from replyrank.pairs import difference_rows, split_by_pair

NAMES = ("length", "bullets")


def _replies():
    return pd.DataFrame([
        {"pair_id": "q1", "side": "a", "chosen": "yes", "length": 2.0, "bullets": 1},
        {"pair_id": "q1", "side": "b", "chosen": "no", "length": 1.0, "bullets": 3},
        {"pair_id": "q2", "side": "b", "chosen": "yes", "length": 1.5, "bullets": 0},
        {"pair_id": "q2", "side": "a", "chosen": "no", "length": 0.5, "bullets": 2},
    ])


def test_difference_rows_symmetric():
    X, y, ids = difference_rows(_replies(), NAMES)
    assert X.shape == (4, 2)
    np.testing.assert_allclose(X[:2], -X[2:])
    assert list(y) == [1, 0, 0, 1]
    assert list(ids) == ["q1", "q2"]


def test_difference_rows_aligns_b_by_pair_id():
    X, _, _ = difference_rows(_replies(), NAMES, symmetric=False)
    np.testing.assert_allclose(X, [[1.0, -2.0], [-1.0, 2.0]])


def test_split_keeps_pairs_together():
    ids = np.array([f"q{i}" for i in range(100)] * 2)
    test = split_by_pair(ids, 0.25, seed=1)
    for pid in np.unique(ids):
        assert len(set(test[ids == pid])) == 1
    assert test.sum() == 50
