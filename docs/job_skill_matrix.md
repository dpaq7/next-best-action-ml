# RBC ML Data Engineer Skill Matrix

Source role: RBC Borealis ML Data Engineer posting on Vector Digital Talent Hub, posted April 22, 2026. The posting emphasizes data pipelines, feature stores, model productionization, AI agents, monitoring, AWS/hybrid infrastructure, and CI/CD for a Next Best Action platform.

## Project Positioning

**Project name:** Next Best Action ML Data Engineering Project

**Portfolio pitch:** A local, runnable implementation of an NBA decisioning platform that turns synthetic banking interactions into validated feature sets, trains a response model, ranks eligible actions, monitors quality and drift, and emits automated DecisionOps recommendations.

## Skill Coverage

| Requested capability | Where it appears in this repo | Talking point |
| --- | --- | --- |
| Python data engineering | `src/nba/data_generation.py`, `src/nba/features.py`, `src/nba/orchestrator.py` | Implements a reproducible batch pipeline with explicit data contracts. |
| Scalable data pipelines | `PipelineOrchestrator` | Pipeline stages are separated so Spark, Glue, Airflow, or Kafka-backed implementations can replace the local adapters. |
| Feature engineering | `FeatureBuilder` | Builds client/action features including rolling offer counts, acceptance rates, and action-category behavior. |
| Feature stores | `LocalFeatureStore` | Persists feature tables and metadata through a feature-store style interface. |
| ML-ready datasets | `FEATURE_COLUMNS` in `src/nba/schemas.py` | Defines a stable model training schema. |
| Model integration | `src/nba/training.py` | Trains and serializes a scikit-learn model artifact with evaluation metrics. |
| Real-time personalized decisioning | `NextBestActionEngine` | Applies eligibility policy and ranks actions for a selected client/channel. |
| AI-driven workflow automation | `DecisionOpsAgent` | Reviews monitoring results and creates operational recommendations. |
| Monitoring and continuous optimization | `src/nba/monitoring.py` | Reports performance metrics, acceptance rate, and feature drift. |
| Governance and data quality | `src/nba/validation.py` | Checks schema, uniqueness, nulls, bounded fields, and impossible event states. |
| DevOps and CI/CD | `.github/workflows/ci.yml` | Runs package install and tests on push and pull request. |
| Communication and business framing | `README.md` | Connects technical implementation to NBA business outcomes and production extension paths. |

## Suggested Resume Bullet

Built a portfolio Next Best Action ML data platform in Python with synthetic banking interaction data, data quality validation, feature-store style materialization, model training, decision ranking, drift monitoring, and CI-backed tests, mirroring production workflows for personalized financial-services decisioning.

## Suggested Demo Flow

1. Run `python -m nba.cli run-pipeline --data-dir data/demo --artifacts-dir artifacts/demo`.
2. Show `data/demo/feature_store/client_action_features.csv` as the reusable ML feature set.
3. Show `artifacts/demo/monitoring_report.json` for model and drift observability.
4. Run `python -m nba.cli recommend --artifacts-dir artifacts/demo --client-id C00042`.
5. Explain how local adapters could be swapped for Spark, Airflow, Feast, SageMaker, Kafka, Glue, Snowflake, or Jenkins.

