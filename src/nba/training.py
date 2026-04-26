from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "balance",
    "credit_score",
    "tenure_months",
    "digital_engagement_score",
    "prior_offers_30d",
    "prior_accepts_30d",
    "historical_accept_rate",
    "category_accept_rate",
]
CATEGORICAL_FEATURES = ["action_id", "action_category", "channel", "placement", "segment"]
TARGET = "target"


@dataclass(frozen=True)
class TrainingMetrics:
    roc_auc: float
    average_precision: float
    train_rows: int
    test_rows: int


def build_model() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", GradientBoostingClassifier(random_state=42)),
        ]
    )


def train_model(features: pd.DataFrame, artifact_path: Path) -> tuple[Pipeline, TrainingMetrics]:
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    x = features[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = features[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )
    model = build_model()
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = TrainingMetrics(
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        average_precision=float(average_precision_score(y_test, probabilities)),
        train_rows=len(x_train),
        test_rows=len(x_test),
    )
    joblib.dump({"model": model, "metrics": asdict(metrics)}, artifact_path)
    return model, metrics

