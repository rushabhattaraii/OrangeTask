"""Linear Bradley-Terry reward model.

P(a preferred over b) = sigmoid(w . (x_a - x_b)), so a reply's reward is w . x. The Orange workflow
(orange/reranker.ows) trains the same model with its Logistic Regression widget; this module is the
batch version used by the nightly job.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .features import FEATURE_NAMES


@dataclass
class RewardModel:
    names: tuple[str, ...] = FEATURE_NAMES
    weights: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURE_NAMES)))
    C: float = 1.0
    trained_on: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RewardModel":
        if X.shape[1] != len(self.names):
            raise ValueError(f"X has {X.shape[1]} columns, model expects {len(self.names)}")
        clf = LogisticRegression(C=self.C, fit_intercept=False, max_iter=5000)
        clf.fit(X, y)
        self.weights = clf.coef_[0].astype(float)
        self.trained_on = int(len(y))
        return self

    def reward(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, float) @ self.weights

    def prefer_proba(self, Xa: np.ndarray, Xb: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.reward(Xa) - self.reward(Xb))))

    def coefficients(self) -> dict[str, float]:
        return {n: round(float(w), 4) for n, w in zip(self.names, self.weights)}

    # --- persistence -------------------------------------------------------------------------
    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"names": list(self.names), "weights": self.weights.tolist(),
                                          "C": self.C, "trained_on": self.trained_on}, indent=2))

    @classmethod
    def load(cls, path) -> "RewardModel":
        d = json.loads(Path(path).read_text())
        return cls(names=tuple(d["names"]), weights=np.array(d["weights"]), C=d["C"], trained_on=d["trained_on"])
