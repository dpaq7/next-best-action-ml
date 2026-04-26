from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from nba.schemas import ActionPolicy
from nba.training import CATEGORICAL_FEATURES, NUMERIC_FEATURES


DEFAULT_POLICIES = [
    ActionPolicy("A_CASHBACK", "credit_card", 620, None, ("mobile", "web", "call_center"), 0.80),
    ActionPolicy("A_SAVINGS", "deposit", 500, None, ("mobile", "web", "branch"), 0.65),
    ActionPolicy("A_INVEST", "wealth", 680, None, ("branch", "mobile", "web"), 0.95),
    ActionPolicy("A_LOAN", "lending", 640, 50_000, ("web", "call_center", "branch"), 0.75),
    ActionPolicy("A_BUDGET", "financial_wellness", 300, None, ("mobile", "web"), 0.55),
]


@dataclass(frozen=True)
class Recommendation:
    client_id: str
    action_id: str
    channel: str
    score: float
    reason: str


def write_default_policy(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(policy) for policy in DEFAULT_POLICIES], indent=2), encoding="utf-8")


class NextBestActionEngine:
    def __init__(self, model: Pipeline, policies: list[ActionPolicy] | None = None):
        self.model = model
        self.policies = policies or DEFAULT_POLICIES

    def recommend(self, client_features: pd.Series, channel: str = "mobile", limit: int = 3) -> list[Recommendation]:
        candidates = []
        for policy in self.policies:
            if channel not in policy.allowed_channels:
                continue
            if int(client_features["credit_score"]) < policy.min_credit_score:
                continue
            if policy.max_balance is not None and float(client_features["balance"]) > policy.max_balance:
                continue
            row = self._candidate_row(client_features, policy, channel)
            probability = float(self.model.predict_proba(row[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1][0])
            score = probability * policy.business_priority
            candidates.append(
                Recommendation(
                    client_id=str(client_features["client_id"]),
                    action_id=policy.action_id,
                    channel=channel,
                    score=round(score, 4),
                    reason=f"Predicted response {probability:.3f} adjusted by business priority {policy.business_priority:.2f}",
                )
            )
        return sorted(candidates, key=lambda item: item.score, reverse=True)[:limit]

    @staticmethod
    def _candidate_row(client_features: pd.Series, policy: ActionPolicy, channel: str) -> pd.DataFrame:
        row = client_features.to_dict()
        row.update(
            {
                "action_id": policy.action_id,
                "action_category": policy.category,
                "channel": channel,
                "placement": "decision_surface",
            }
        )
        return pd.DataFrame([row])

