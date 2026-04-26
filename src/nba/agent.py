from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

from nba.monitoring import MonitoringReport


@dataclass(frozen=True)
class AgentRecommendation:
    severity: str
    action: str
    rationale: str


class DecisionOpsAgent:
    """Rule-guided workflow automation agent for NBA operations."""

    def review(self, report: MonitoringReport) -> list[AgentRecommendation]:
        recommendations: list[AgentRecommendation] = []
        if report.roc_auc < 0.62:
            recommendations.append(
                AgentRecommendation(
                    severity="high",
                    action="Open model retraining investigation",
                    rationale=f"ROC AUC is {report.roc_auc:.3f}, below the 0.620 operating threshold.",
                )
            )
        if report.acceptance_rate < 0.08:
            recommendations.append(
                AgentRecommendation(
                    severity="medium",
                    action="Review action eligibility and offer fatigue rules",
                    rationale=f"Acceptance rate is {report.acceptance_rate:.3f}, indicating weak action relevance.",
                )
            )
        for metric in report.drift:
            if abs(metric.relative_change) > 0.15:
                recommendations.append(
                    AgentRecommendation(
                        severity="medium",
                        action=f"Investigate feature drift for {metric.feature}",
                        rationale=(
                            f"{metric.feature} shifted by {metric.relative_change:.1%} "
                            "between baseline and current windows."
                        ),
                    )
                )
        if not recommendations:
            recommendations.append(
                AgentRecommendation(
                    severity="info",
                    action="Continue scheduled monitoring",
                    rationale="No monitored metric breached the current operating thresholds.",
                )
            )
        return recommendations

    @staticmethod
    def write(recommendations: list[AgentRecommendation], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(item) for item in recommendations], indent=2), encoding="utf-8")

