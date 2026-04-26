# Next Best Action ML Data Engineering Project

This project is a portfolio-ready implementation of a banking-style **Next Best Action (NBA)** platform. It is designed around the ML Data Engineer skills requested in the RBC Borealis posting: data pipelines, feature engineering, feature-store style materialization, model training, decision serving, workflow automation, monitoring, and CI/CD.

The code uses synthetic retail-banking client interactions, so it is safe to run locally and does not require external data.

## What This Demonstrates

| Job skill | Project evidence |
| --- | --- |
| Scalable data pipelines | `nba.orchestrator.PipelineOrchestrator` runs ingestion, validation, feature building, training, scoring, and monitoring as explicit pipeline steps. |
| ML-ready datasets | `nba.features.FeatureBuilder` creates point-in-time client/action training rows. |
| Feature stores | `nba.feature_store.LocalFeatureStore` persists feature sets with metadata and versioned names. |
| Model integration | `nba.training.train_model` trains an NBA response model and writes model artifacts. |
| Real-time decisioning | `nba.decisioning.NextBestActionEngine` ranks eligible actions for a client. |
| AI-driven automation | `nba.agent.DecisionOpsAgent` inspects run metrics and recommends operational actions. |
| Data quality and governance | `nba.validation.validate_events` performs schema and quality checks before features are built. |
| Monitoring | `nba.monitoring.MonitoringReport` reports model metrics and feature drift. |
| DevOps / CI | `.github/workflows/ci.yml` runs lint-free test verification with `pytest`. |

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m nba.cli run-pipeline --data-dir data/demo --artifacts-dir artifacts/demo
python -m nba.cli recommend --artifacts-dir artifacts/demo --client-id C00042
```

Run tests:

```bash
pytest
```

## Pipeline Output

A successful pipeline run creates:

- `data/demo/raw/events.csv`: synthetic client interaction events
- `data/demo/feature_store/client_action_features.csv`: ML-ready feature table
- `artifacts/demo/model.joblib`: trained response model
- `artifacts/demo/decision_policy.json`: action eligibility and channel policy
- `artifacts/demo/monitoring_report.json`: quality, performance, and drift report
- `artifacts/demo/agent_recommendations.json`: automated operational recommendations

## Architecture

```mermaid
flowchart LR
    A["Synthetic banking events"] --> B["Data validation"]
    B --> C["Feature engineering"]
    C --> D["Local feature store"]
    D --> E["Model training"]
    E --> F["Decision engine"]
    F --> G["Client recommendations"]
    E --> H["Monitoring report"]
    H --> I["DecisionOps agent"]
```

## Why This Project Fits The Posting

The RBC role is centered on enabling data and ML capabilities for a hyper-personalized NBA platform. This project mirrors that domain with a realistic end-to-end workflow:

1. Create reliable client/action interaction data.
2. Validate quality before downstream use.
3. Build governed, reusable ML features.
4. Train a decisioning model.
5. Rank offers through an eligibility-aware decision engine.
6. Monitor model quality and feature drift.
7. Use an automation agent to reduce manual operational review.

The local implementation is intentionally lightweight, but the boundaries are production-oriented. The same interfaces can be backed by Spark, Airflow, Feast, SageMaker, Kafka, Glue, Snowflake, or Jenkins in a larger environment.

