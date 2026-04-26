from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from nba.agent import DecisionOpsAgent
from nba.data_generation import generate_events
from nba.decisioning import write_default_policy
from nba.feature_store import LocalFeatureStore
from nba.features import FeatureBuilder
from nba.monitoring import build_monitoring_report
from nba.training import train_model
from nba.validation import validate_events


@dataclass(frozen=True)
class PipelineRunSummary:
    events: int
    feature_rows: int
    roc_auc: float
    average_precision: float
    agent_actions: int


class PipelineOrchestrator:
    def __init__(self, data_dir: Path, artifacts_dir: Path):
        self.data_dir = data_dir
        self.artifacts_dir = artifacts_dir
        self.feature_store = LocalFeatureStore(data_dir / "feature_store")

    def run(self, rows: int = 5_000, seed: int = 7) -> PipelineRunSummary:
        events_path = self.data_dir / "raw" / "events.csv"
        events = generate_events(events_path, rows=rows, seed=seed)

        validation = validate_events(events)
        if not validation.passed:
            raise ValueError(f"Data validation failed: {validation.errors}")

        features = FeatureBuilder().build(events)
        self.feature_store.write("client_action_features", features, created_by="PipelineOrchestrator")

        model, metrics = train_model(features, self.artifacts_dir / "model.joblib")
        del model

        write_default_policy(self.artifacts_dir / "decision_policy.json")
        report = build_monitoring_report(features, metrics)
        report.write(self.artifacts_dir / "monitoring_report.json")

        recommendations = DecisionOpsAgent().review(report)
        DecisionOpsAgent.write(recommendations, self.artifacts_dir / "agent_recommendations.json")

        return PipelineRunSummary(
            events=len(events),
            feature_rows=len(features),
            roc_auc=metrics.roc_auc,
            average_precision=metrics.average_precision,
            agent_actions=len(recommendations),
        )

    def latest_client_features(self, client_id: str) -> pd.Series:
        features = self.feature_store.read("client_action_features")
        matches = features[features["client_id"] == client_id]
        if matches.empty:
            raise ValueError(f"Unknown client_id: {client_id}")
        return matches.iloc[-1]

    @staticmethod
    def summary_dict(summary: PipelineRunSummary) -> dict[str, float | int]:
        return asdict(summary)

