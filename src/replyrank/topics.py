"""Support topics and the keywords used to measure whether a reply stays on topic.

The topic of each prompt comes from the ticket router; replies are judged against its keyword list.
"""
from __future__ import annotations

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "billing": ("invoice", "charge", "billing", "plan", "refund"),
    "password": ("password", "reset", "link", "email", "sign in"),
    "export": ("export", "csv", "report", "columns", "download"),
    "sync": ("sync", "bank", "connection", "transactions", "feed"),
    "permissions": ("permission", "role", "team", "access", "admin"),
    "tax": ("tax", "rate", "vat", "invoice", "region"),
}


def keywords_for(topic: str) -> tuple[str, ...]:
    try:
        return TOPIC_KEYWORDS[topic]
    except KeyError as exc:  # unknown topics must not silently score 0 overlap
        raise KeyError(f"unknown topic {topic!r}; known: {sorted(TOPIC_KEYWORDS)}") from exc
