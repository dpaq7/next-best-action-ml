from __future__ import annotations

import joblib

from nba.decisioning import NextBestActionEngine
from nba.feature_store import LocalFeatureStore
from nba.orchestrator import PipelineOrchestrator


def test_pipeline_creates_features_model_and_recommendations(tmp_path):
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    orchestrator = PipelineOrchestrator(data_dir, artifacts_dir)

    summary = orchestrator.run(rows=1_000, seed=12)

    assert summary.events == 1_000
    assert summary.feature_rows == 1_000
    assert 0.5 <= summary.roc_auc <= 1.0
    assert (artifacts_dir / "model.joblib").exists()
    assert (artifacts_dir / "monitoring_report.json").exists()
    assert (artifacts_dir / "agent_recommendations.json").exists()

    features = LocalFeatureStore(data_dir / "feature_store").read("client_action_features")
    bundle = joblib.load(artifacts_dir / "model.joblib")
    engine = NextBestActionEngine(bundle["model"])
    recommendations = engine.recommend(features.iloc[-1], channel="mobile", limit=2)

    assert recommendations
    assert recommendations == sorted(recommendations, key=lambda item: item.score, reverse=True)

