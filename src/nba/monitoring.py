from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import pandas as pd

from nba.training import TrainingMetrics


@dataclass(frozen=True)
class DriftMetric:
    feature: str
    baseline_mean: float
    current_mean: float
    relative_change: float


@dataclass(frozen=True)
class MonitoringReport:
    row_count: int
    acceptance_rate: float
    roc_auc: float
    average_precision: float
    drift: list[DriftMetric]

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_monitoring_report(features: pd.DataFrame, metrics: TrainingMetrics) -> MonitoringReport:
    split = int(len(features) * 0.7)
    baseline = features.iloc[:split]
    current = features.iloc[split:]
    drift_features = ["balance", "credit_score", "digital_engagement_score", "historical_accept_rate"]
    drift = []
    for feature in drift_features:
        baseline_mean = float(baseline[feature].mean())
        current_mean = float(current[feature].mean())
        denominator = abs(baseline_mean) if baseline_mean else 1.0
        drift.append(
            DriftMetric(
                feature=feature,
                baseline_mean=round(baseline_mean, 4),
                current_mean=round(current_mean, 4),
                relative_change=round((current_mean - baseline_mean) / denominator, 4),
            )
        )
    return MonitoringReport(
        row_count=len(features),
        acceptance_rate=float(features["target"].mean()),
        roc_auc=metrics.roc_auc,
        average_precision=metrics.average_precision,
        drift=drift,
    )

