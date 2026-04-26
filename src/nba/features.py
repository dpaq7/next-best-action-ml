from __future__ import annotations

import pandas as pd

from nba.schemas import FEATURE_COLUMNS


class FeatureBuilder:
    """Build point-in-time client/action features for NBA response modeling."""

    def build(self, events: pd.DataFrame) -> pd.DataFrame:
        events = events.copy()
        events["event_ts"] = pd.to_datetime(events["event_ts"])
        events = events.sort_values(["client_id", "event_ts"])

        client_rollups = (
            events.groupby("client_id", group_keys=False)
            .rolling("30D", on="event_ts")[["offered", "accepted"]]
            .sum()
            .reset_index()
        )
        client_rollups = client_rollups.rename(
            columns={"offered": "prior_offers_30d", "accepted": "prior_accepts_30d"}
        )
        client_rollups[["prior_offers_30d", "prior_accepts_30d"]] = (
            client_rollups[["prior_offers_30d", "prior_accepts_30d"]] - events[["offered", "accepted"]].to_numpy()
        ).clip(lower=0)

        features = events.reset_index(drop=True).join(
            client_rollups[["prior_offers_30d", "prior_accepts_30d"]].reset_index(drop=True)
        )
        features["historical_accept_rate"] = (
            features["prior_accepts_30d"] / features["prior_offers_30d"].replace(0, pd.NA)
        ).fillna(0)

        category_rates = (
            features.groupby(["client_id", "action_category"])["accepted"]
            .expanding()
            .mean()
            .shift(1)
            .reset_index(level=[0, 1], drop=True)
        )
        features["category_accept_rate"] = category_rates.fillna(features["historical_accept_rate"])
        features["target"] = features["accepted"].astype(int)
        return features[FEATURE_COLUMNS]

