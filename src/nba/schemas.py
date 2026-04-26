from __future__ import annotations

from dataclasses import dataclass


EVENT_COLUMNS = [
    "event_id",
    "client_id",
    "event_ts",
    "channel",
    "segment",
    "action_id",
    "action_category",
    "placement",
    "offered",
    "accepted",
    "balance",
    "credit_score",
    "tenure_months",
    "digital_engagement_score",
]

FEATURE_COLUMNS = [
    "client_id",
    "action_id",
    "action_category",
    "channel",
    "placement",
    "segment",
    "balance",
    "credit_score",
    "tenure_months",
    "digital_engagement_score",
    "prior_offers_30d",
    "prior_accepts_30d",
    "historical_accept_rate",
    "category_accept_rate",
    "target",
]


@dataclass(frozen=True)
class ActionPolicy:
    action_id: str
    category: str
    min_credit_score: int
    max_balance: float | None
    allowed_channels: tuple[str, ...]
    business_priority: float

