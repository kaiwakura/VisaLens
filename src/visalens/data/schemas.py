"""Shared column definitions and lightweight schema validation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

# I-129 "basis for classification" categories published by the USCIS data hub.
USCIS_CATEGORIES: dict[str, str] = {
    "new_employment": "New Employment",
    "new_concurrent": "New Concurrent",
    "change_of_employer": "Change of Employer",
    "continuation": "Continuation",
    "change_same_employer": "Change with Same Employer",
    "amended": "Amended",
}


class SchemaError(ValueError):
    """Raised when a source file does not have the columns the pipeline expects."""


def validate_columns(
    df: pd.DataFrame, required: Iterable[str] | Mapping[str, str], source: str
) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{source}: missing columns {missing}; found {list(df.columns)}")


def check_unique(df: pd.DataFrame, keys: list[str], source: str) -> None:
    dupes = df.duplicated(keys).sum()
    if dupes:
        raise SchemaError(f"{source}: {dupes} duplicate rows on {keys}")


def check_range(series: pd.Series, low: float | None, high: float | None, source: str) -> None:
    values = series.dropna()
    if low is not None and (values < low).any():
        raise SchemaError(f"{source}: {series.name} has values below {low}")
    if high is not None and (values > high).any():
        raise SchemaError(f"{source}: {series.name} has values above {high}")
