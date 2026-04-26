from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class FeatureSetMetadata:
    name: str
    row_count: int
    columns: list[str]
    created_by: str


class LocalFeatureStore:
    """Small local feature store abstraction with metadata for portfolio demos."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, frame: pd.DataFrame, created_by: str) -> FeatureSetMetadata:
        feature_path = self.root / f"{name}.csv"
        metadata_path = self.root / f"{name}.metadata.json"
        frame.to_csv(feature_path, index=False)
        metadata = FeatureSetMetadata(
            name=name,
            row_count=len(frame),
            columns=list(frame.columns),
            created_by=created_by,
        )
        metadata_path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")
        return metadata

    def read(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.root / f"{name}.csv")

