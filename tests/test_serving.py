import numpy as np
import pytest

from replyrank.reward_model import RewardModel
from replyrank.serving import Reranker

SHORT = "Open Settings > Billing to see the invoice."
LONG = SHORT + " I think the charge is the renewal for your plan. The refund takes 5 days."


def test_reranker_picks_highest_reward():
    model = RewardModel(weights=np.array([1.0, 0, 0, 0, 0]))  # rewards length only
    assert Reranker(model, n=2).choose([SHORT, LONG], "billing") == LONG


def test_reranker_truncates_to_n():
    model = RewardModel(weights=np.array([1.0, 0, 0, 0, 0]))
    assert Reranker(model, n=1).rank([SHORT, LONG], "billing").index == 0


def test_reranker_rejects_empty():
    with pytest.raises(ValueError):
        Reranker(RewardModel()).rank([], "billing")
