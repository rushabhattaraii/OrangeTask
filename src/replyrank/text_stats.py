"""Low-level text statistics used by the feature extractor.

Kept separate from :mod:`replyrank.features` so the counting rules can be unit-tested on their own
and reused by the labelling tools.
"""
from __future__ import annotations

import re
from functools import lru_cache

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?|[^\sA-Za-z0-9]")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_MENU_PATH_RE = re.compile(r"\b[A-Z][\w ]{1,30}\s>\s[A-Z][\w ]{1,30}")

HEDGE_PHRASES = (
    "i think",
    "it may be",
    "possibly",
    "i'm not completely sure",
    "it might be the case",
    "as far as i know",
    "perhaps",
    "probably",
)

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from get has have how i if in is it its
    my me no not of on or so that the their there this to was we what when where which who why
    will with you your i'm can't don't won't""".split()
)


def tokens(text: str) -> list[str]:
    """Word and punctuation tokens. Menu separators (">") count as punctuation tokens."""
    return _TOKEN_RE.findall(text)


def word_tokens(text: str) -> list[str]:
    return [t.lower() for t in tokens(text) if t[0].isalnum()]


def n_tokens(text: str) -> int:
    """Whitespace-delimited token count, the unit used for reply length everywhere in the project."""
    return len(text.replace(">", " ").split())


def sentences(text: str) -> list[str]:
    body = text.split("\n\nSteps:\n")[0]
    return [s for s in _SENT_RE.split(body.strip()) if s]


def bullet_lines(text: str) -> list[str]:
    return [m.group(0) for m in _BULLET_RE.finditer(text)]


def n_bullets(text: str) -> int:
    return len(bullet_lines(text))


def n_hedges(text: str) -> int:
    low = text.lower()
    return sum(low.count(h) for h in HEDGE_PHRASES)


def n_specifics(text: str) -> int:
    """Concrete details: numbers and menu paths such as ``Settings > Billing``."""
    return len(_NUMBER_RE.findall(text)) + len(_MENU_PATH_RE.findall(text))


@lru_cache(maxsize=4096)
def content_words(text: str) -> frozenset[str]:
    return frozenset(w for w in word_tokens(text) if w not in STOPWORDS and len(w) > 2)


def keyword_overlap(reply: str, keywords: tuple[str, ...]) -> float:
    """Share of the reply's sentences that mention at least one topic keyword (0..1)."""
    sents = sentences(reply)
    if not sents:
        return 0.0
    kws = tuple(k.lower() for k in keywords)
    hit = sum(1 for s in sents if any(k in s.lower() for k in kws))
    return hit / len(sents)


def repetition_rate(text: str) -> float:
    """Share of sentences that appear more than once in the reply."""
    sents = [s.strip().lower() for s in sentences(text)]
    if not sents:
        return 0.0
    seen, dup = set(), 0
    for s in sents:
        if s in seen:
            dup += 1
        seen.add(s)
    return dup / len(sents)
