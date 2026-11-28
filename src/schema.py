"""Canonical medical schema definitions, validator, and dataset adapter base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


CANONICAL_FEATURES: tuple[str, ...] = (
    "age_years",
    "gender",
    "height",
    "weight",
    "bmi",
    "systolic_bp",
    "diastolic_bp",
    "pulse_pressure",
    "map",
    "cholesterol",
    "glucose",
    "smoke",
    "alco",
    "active",
)

TARGET_COLUMN: str = "cardio_target"

CANONICAL_COLUMNS: tuple[str, ...] = (*CANONICAL_FEATURES, TARGET_COLUMN)


class SchemaValidationError(ValueError):
    """Raised when a dataset violates canonical medical schema constraints."""


@dataclass(frozen=True)
class ValidationReport:
    """Summary of canonical schema validation checks."""

    row_count: int
    column_count: int
    null_count: int
    negative_value_count: int
    missing_columns: tuple[str, ...]
    unexpected_columns: tuple[str, ...]
    passed: bool


class CanonicalMedicalSchemaValidator:
    """Validates that a DataFrame conforms to VascuVision's canonical medical schema."""

    def __init__(
        self,
        required_columns: Iterable[str] = CANONICAL_COLUMNS,
        strict_columns: bool = True,
    ) -> None:
        self.required_columns: tuple[str, ...] = tuple(required_columns)
        self.strict_columns: bool = strict_columns

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """Validate columns, zero nulls, and non-negative numeric values.

        Raises:
            SchemaValidationError: If any validation constraint fails.
        """
        if df.empty:
            raise SchemaValidationError("Validated DataFrame is empty.")

        missing_columns = tuple(col for col in self.required_columns if col not in df.columns)
        unexpected_columns = (
            tuple(col for col in df.columns if col not in self.required_columns)
            if self.strict_columns
            else ()
        )

        null_counts = df.isna().sum()
        total_nulls = int(null_counts.sum())

        numeric_df = df.select_dtypes(include="number")
        non_numeric_cols = [col for col in df.columns if col not in numeric_df.columns]
        negative_counts = (numeric_df < 0).sum()
        total_negatives = int(negative_counts.sum())

        passed = (
            not missing_columns
            and not unexpected_columns
            and not non_numeric_cols
            and total_nulls == 0
            and total_negatives == 0
        )

        report = ValidationReport(
            row_count=len(df),
            column_count=len(df.columns),
            null_count=total_nulls,
            negative_value_count=total_negatives,
            missing_columns=missing_columns,
            unexpected_columns=unexpected_columns,
            passed=passed,
        )

        errors: list[str] = []
        if missing_columns:
            errors.append(f"Missing required columns: {list(missing_columns)}")
        if unexpected_columns:
            errors.append(f"Unexpected columns present: {list(unexpected_columns)}")
        if non_numeric_cols:
            errors.append(f"Non-numeric columns present: {non_numeric_cols}")
        if total_nulls > 0:
            bad_nulls = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
            errors.append(f"Null values detected ({total_nulls} total): {bad_nulls}")
        if total_negatives > 0:
            bad_negs = {col: int(cnt) for col, cnt in negative_counts.items() if cnt > 0}
            errors.append(f"Negative values detected ({total_negatives} total): {bad_negs}")

        if errors:
            raise SchemaValidationError(" | ".join(errors))

        return report


class BaseDatasetAdapter(ABC):
    """Abstract base class for adapting raw clinical datasets into canonical form."""

    def __init__(self, validator: CanonicalMedicalSchemaValidator | None = None) -> None:
        self.validator = validator or CanonicalMedicalSchemaValidator()

    @abstractmethod
    def load_raw(self, input_path: Path) -> pd.DataFrame:
        """Load the raw dataset from disk."""

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean, filter, and engineer canonical clinical features."""

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """Run canonical schema validation on a transformed DataFrame."""
        return self.validator.validate(df)

    def run(self, input_path: Path) -> tuple[pd.DataFrame, ValidationReport]:
        """Load raw data, apply transformations, and validate the canonical output."""
        raw_df = self.load_raw(input_path)
        cleaned_df = self.transform(raw_df)
        report = self.validate(cleaned_df)
        return cleaned_df, report
