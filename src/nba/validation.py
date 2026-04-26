from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nba.schemas import EVENT_COLUMNS


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    errors: list[str]
    row_count: int


def validate_events(events: pd.DataFrame) -> ValidationResult:
    errors: list[str] = []
    missing = sorted(set(EVENT_COLUMNS) - set(events.columns))
    if missing:
        errors.append(f"Missing columns: {missing}")

    if events.empty:
        errors.append("Event dataset is empty")

    if "event_id" in events and events["event_id"].duplicated().any():
        errors.append("event_id must be unique")

    for column in ["client_id", "action_id", "channel", "segment"]:
        if column in events and events[column].isna().any():
            errors.append(f"{column} contains null values")

    bounded_columns = {
        "accepted": (0, 1),
        "offered": (0, 1),
        "credit_score": (300, 900),
        "digital_engagement_score": (0, 1),
    }
    for column, (lower, upper) in bounded_columns.items():
        if column in events and not events[column].between(lower, upper).all():
            errors.append(f"{column} contains values outside [{lower}, {upper}]")

    if {"accepted", "offered"}.issubset(events.columns):
        impossible_accepts = (events["accepted"] > events["offered"]).sum()
        if impossible_accepts:
            errors.append("accepted cannot exceed offered")

    return ValidationResult(passed=not errors, errors=errors, row_count=len(events))

