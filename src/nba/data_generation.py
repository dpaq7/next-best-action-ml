from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


CHANNELS = np.array(["mobile", "web", "branch", "call_center"])
SEGMENTS = np.array(["mass", "emerging_affluent", "high_net_worth", "student"])
ACTIONS = pd.DataFrame(
    [
        ("A_CASHBACK", "credit_card", "homepage", 620),
        ("A_SAVINGS", "deposit", "inbox", 500),
        ("A_INVEST", "wealth", "advisor_prompt", 680),
        ("A_LOAN", "lending", "banner", 640),
        ("A_BUDGET", "financial_wellness", "mobile_card", 300),
    ],
    columns=["action_id", "action_category", "placement", "min_credit_score"],
)


def generate_events(output_path: Path, rows: int = 5_000, seed: int = 7) -> pd.DataFrame:
    """Generate synthetic banking NBA interaction events."""
    rng = np.random.default_rng(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    client_ids = np.array([f"C{i:05d}" for i in range(max(100, rows // 12))])
    client_profile = pd.DataFrame(
        {
            "client_id": client_ids,
            "segment": rng.choice(SEGMENTS, size=len(client_ids), p=[0.48, 0.25, 0.12, 0.15]),
            "balance": rng.gamma(shape=2.2, scale=8_000, size=len(client_ids)).round(2),
            "credit_score": rng.normal(690, 85, size=len(client_ids)).clip(300, 900).round().astype(int),
            "tenure_months": rng.integers(1, 180, size=len(client_ids)),
            "digital_engagement_score": rng.beta(2.5, 2.0, size=len(client_ids)).round(3),
        }
    )

    sampled_clients = pd.DataFrame({"client_id": rng.choice(client_ids, size=rows)})
    sampled_actions = ACTIONS.sample(n=rows, replace=True, random_state=seed).reset_index(drop=True)
    events = sampled_clients.join(sampled_actions).merge(client_profile, on="client_id", how="left")
    events["channel"] = rng.choice(CHANNELS, size=rows, p=[0.48, 0.27, 0.1, 0.15])
    start = pd.Timestamp("2026-01-01")
    offsets = rng.integers(0, 90 * 24 * 60, size=rows)
    events["event_ts"] = start + pd.to_timedelta(offsets, unit="m")
    events = events.sort_values("event_ts").reset_index(drop=True)

    segment_boost = events["segment"].map(
        {"mass": 0.00, "emerging_affluent": 0.18, "high_net_worth": 0.32, "student": -0.15}
    )
    channel_boost = events["channel"].map({"mobile": 0.22, "web": 0.12, "branch": 0.08, "call_center": -0.08})
    eligibility_penalty = np.where(events["credit_score"] < events["min_credit_score"], -0.85, 0.12)
    wealth_match = np.where((events["action_category"] == "wealth") & (events["balance"] > 30_000), 0.55, 0.0)
    lending_match = np.where(
        (events["action_category"] == "lending") & (events["balance"] < 35_000) & (events["credit_score"] > 660),
        0.35,
        0.0,
    )
    deposit_match = np.where((events["action_category"] == "deposit") & (events["balance"] > 12_000), 0.28, 0.0)
    budget_match = np.where((events["action_category"] == "financial_wellness") & (events["balance"] < 8_000), 0.42, 0.0)
    logit = (
        -2.1
        + segment_boost
        + channel_boost
        + eligibility_penalty
        + wealth_match
        + lending_match
        + deposit_match
        + budget_match
        + events["digital_engagement_score"] * 1.5
        + (events["tenure_months"] > 36).astype(float) * 0.12
    )
    probability = 1 / (1 + np.exp(-logit))
    events["offered"] = 1
    events["accepted"] = rng.binomial(1, probability).astype(int)
    events["event_id"] = [f"E{i:07d}" for i in range(rows)]

    events = events[
        [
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
    ]
    events.to_csv(output_path, index=False)
    return events
