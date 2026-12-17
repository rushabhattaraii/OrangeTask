"""Serving-side reranker: the code path the support assistant calls for every ticket reply.

The assistant samples ``n`` candidate replies, this module scores them with the reward model and
returns the one to send. It must stay cheap: features are text statistics, the model is linear.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import extract
from .reward_model import RewardModel


@dataclass
class Ranked:
    index: int
    reward: float
    rewards: list[float]


class Reranker:
    def __init__(self, model: RewardModel, n: int = 16):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.model = model
        self.n = n

    def rank(self, replies: list[str], topic: str) -> Ranked:
        if not replies:
            raise ValueError("no candidate replies")
        replies = replies[: self.n]
        X = np.array([extract(r, topic).vector(self.model.names) for r in replies])
        rewards = self.model.reward(X)
        best = int(np.argmax(rewards))  # first max wins, same tie rule as selection.best_of_n
        return Ranked(index=best, reward=float(rewards[best]), rewards=[float(r) for r in rewards])

    def choose(self, replies: list[str], topic: str) -> str:
        return replies[self.rank(replies, topic).index]
