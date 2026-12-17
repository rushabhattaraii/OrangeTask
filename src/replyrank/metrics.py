"""Offline metrics for the reward model and the best-of-n reranker."""
from __future__ import annotations

import numpy as np
import pandas as pd


def pair_accuracy(model, X: np.ndarray, y: np.ndarray) -> float:
    """Share of held-out difference rows where the model agrees with the labeller."""
    return float(((model.reward(X) > 0).astype(int) == y).mean())


def mean_reward(picks: pd.DataFrame) -> float:
    return float(picks["reward"].mean())


def mean_length_ratio(picks: pd.DataFrame, baseline: pd.DataFrame) -> float:
    """Average length of served replies relative to serving the first sample (n = 1)."""
    return float(picks["length"].mean() / baseline["length"].mean())


def win_rate(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """P(a beats b) per prompt, ties counted as half a win."""
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    return float((a > b).mean() + 0.5 * (a == b).mean())


def bootstrap_ci(values, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def summarize_curve(curve: dict[int, pd.DataFrame]) -> pd.DataFrame:
    base = curve[min(curve)]
    rows = []
    for n, picks in sorted(curve.items()):
        rows.append({"n": n, "mean_reward": round(mean_reward(picks), 3),
                     "length_ratio": round(mean_length_ratio(picks, base), 3)})
    return pd.DataFrame(rows)
