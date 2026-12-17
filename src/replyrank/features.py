"""Reply features consumed by the reward model.

Every feature must be computable from the reply text and the prompt's topic alone, at serving time,
for all n candidates of a request (see docs/feature_spec.md).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from . import text_stats as ts
from .topics import keywords_for

FEATURE_NAMES: tuple[str, ...] = ("length", "bullets", "overlap", "specifics", "hedges")
EXTRA_FEATURES: tuple[str, ...] = ("sentences", "repetition")


@dataclass(frozen=True)
class ReplyFeatures:
    length: float        # hundreds of tokens
    bullets: int         # bulleted / numbered lines
    overlap: float       # share of sentences on the ticket's topic (0..1)
    specifics: int       # numbers and menu paths
    hedges: int          # hedging phrases
    sentences: int       # prose sentences (diagnostic only)
    repetition: float    # share of repeated sentences (diagnostic only)

    def vector(self, names: tuple[str, ...] = FEATURE_NAMES) -> list[float]:
        d = asdict(self)
        return [float(d[n]) for n in names]


def extract(reply: str, topic: str) -> ReplyFeatures:
    return ReplyFeatures(
        length=round(ts.n_tokens(reply) / 100.0, 3),
        bullets=ts.n_bullets(reply),
        overlap=round(ts.keyword_overlap(reply, keywords_for(topic)), 4),
        specifics=ts.n_specifics(reply),
        hedges=ts.n_hedges(reply),
        sentences=len(ts.sentences(reply)),
        repetition=round(ts.repetition_rate(reply), 4),
    )


def extract_many(replies, topics) -> list[ReplyFeatures]:
    return [extract(r, t) for r, t in zip(replies, topics)]
