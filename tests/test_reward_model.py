import numpy as np
import pytest

from replyrank.reward_model import RewardModel


def _data(rng, w=(1.0, -2.0, 0.5), n=4000):
    X = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-X @ np.array(w)))
    return X, (rng.random(n) < p).astype(int)


def test_fit_recovers_weight_signs(rng):
    X, y = _data(rng)
    m = RewardModel(names=("a", "b", "c"), C=10).fit(X, y)
    assert np.sign(m.weights).tolist() == [1, -1, 1]


def test_prefer_proba_is_symmetric(rng):
    X, y = _data(rng)
    m = RewardModel(names=("a", "b", "c")).fit(X, y)
    xa, xb = X[:5], X[5:10]
    np.testing.assert_allclose(m.prefer_proba(xa, xb) + m.prefer_proba(xb, xa), 1.0)


def test_wrong_width_raises(rng):
    X, y = _data(rng)
    with pytest.raises(ValueError):
        RewardModel(names=("a", "b")).fit(X, y)


def test_save_load_roundtrip(tmp_path, rng):
    X, y = _data(rng)
    m = RewardModel(names=("a", "b", "c")).fit(X, y)
    m.save(tmp_path / "rm.json")
    m2 = RewardModel.load(tmp_path / "rm.json")
    np.testing.assert_allclose(m.weights, m2.weights)
    assert m2.names == ("a", "b", "c")
