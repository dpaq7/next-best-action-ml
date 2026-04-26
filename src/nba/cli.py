from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import joblib

from nba.decisioning import NextBestActionEngine
from nba.orchestrator import PipelineOrchestrator


def run_pipeline(args: argparse.Namespace) -> None:
    orchestrator = PipelineOrchestrator(Path(args.data_dir), Path(args.artifacts_dir))
    summary = orchestrator.run(rows=args.rows, seed=args.seed)
    print(json.dumps(PipelineOrchestrator.summary_dict(summary), indent=2))


def recommend(args: argparse.Namespace) -> None:
    artifacts_dir = Path(args.artifacts_dir)
    data_dir = Path(args.data_dir)
    bundle = joblib.load(artifacts_dir / "model.joblib")
    orchestrator = PipelineOrchestrator(data_dir, artifacts_dir)
    client_features = orchestrator.latest_client_features(args.client_id)
    engine = NextBestActionEngine(bundle["model"])
    recommendations = engine.recommend(client_features, channel=args.channel, limit=args.limit)
    print(json.dumps([asdict(item) for item in recommendations], indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Next-best-action ML data engineering demo")
    subparsers = parser.add_subparsers(required=True)

    run = subparsers.add_parser("run-pipeline", help="Run the full NBA ML pipeline")
    run.add_argument("--data-dir", default="data/demo")
    run.add_argument("--artifacts-dir", default="artifacts/demo")
    run.add_argument("--rows", type=int, default=5_000)
    run.add_argument("--seed", type=int, default=7)
    run.set_defaults(func=run_pipeline)

    rec = subparsers.add_parser("recommend", help="Score next-best-action recommendations")
    rec.add_argument("--data-dir", default="data/demo")
    rec.add_argument("--artifacts-dir", default="artifacts/demo")
    rec.add_argument("--client-id", required=True)
    rec.add_argument("--channel", default="mobile")
    rec.add_argument("--limit", type=int, default=3)
    rec.set_defaults(func=recommend)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

