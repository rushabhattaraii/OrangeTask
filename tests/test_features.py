import pytest

from replyrank.features import FEATURE_NAMES, extract
from replyrank.topics import keywords_for

REPLY = ("I think the second charge is the renewal for the plan. Open Settings > Billing > Invoices "
         "and compare the last 2 invoices.\n\nSteps:\n- Go to Settings > Billing.\n- Open the Invoices tab.")


def test_extract_values():
    f = extract(REPLY, "billing")
    assert f.bullets == 2
    assert f.hedges == 1
    assert f.overlap == 1.0
    assert f.specifics >= 3
    assert 0.2 < f.length < 0.5


def test_vector_order_matches_feature_names():
    f = extract(REPLY, "billing")
    assert f.vector() == [float(getattr(f, n)) for n in FEATURE_NAMES]


def test_unknown_topic_raises():
    with pytest.raises(KeyError):
        keywords_for("weather")
