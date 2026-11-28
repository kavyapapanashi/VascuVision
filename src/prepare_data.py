"""Phase 1: Data validation, cleaning, and clinical feature engineering for VascuVision."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import (  # noqa: E402
    CANONICAL_COLUMNS,
    BaseDatasetAdapter,
    CanonicalMedicalSchemaValidator,
    ValidationReport,
)


DEFAULT_INPUT_PATH = Path("data/raw/cardio_train.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/cardio_cleaned.csv")

RAW_COLUMN_RENAMES: dict[str, str] = {
    "ap_hi": "systolic_bp",
    "ap_lo": "diastolic_bp",
    "gluc": "glucose",
    "cardio": "cardio_target",
}

GENDER_MAPPING: dict[int, int] = {
    1: 0,  # Female
    2: 1,  # Male
}


@dataclass(frozen=True)
class CleaningStats:
    """Summary metrics produced during dataset preparation."""

    raw_rows: int
    dropped_rows: int
    clean_rows: int
    validation_report: ValidationReport
    target_balance: dict[int, int]


class CardioTrainAdapter(BaseDatasetAdapter):
    """Dataset adapter for Kaggle Cardiovascular Disease (`cardio_train.csv`)."""

    def load_raw(self, input_path: Path) -> pd.DataFrame:
        """Load the semicolon-delimited raw CSV dataset."""
        return pd.read_csv(input_path, sep=";")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rename columns, remap gender, drop outliers, and engineer clinical features."""
        cleaned = df.rename(columns=RAW_COLUMN_RENAMES).copy()

        # Remap gender: 1 -> 0 (Female), 2 -> 1 (Male)
        cleaned["gender"] = cleaned["gender"].map(GENDER_MAPPING)
        cleaned = cleaned.dropna(subset=["gender"])
        cleaned["gender"] = cleaned["gender"].astype(int)

        # Apply strict physiological outlier filters
        valid_mask = (
            cleaned["systolic_bp"].between(80, 240, inclusive="both")
            & cleaned["diastolic_bp"].between(40, 150, inclusive="both")
            & (cleaned["systolic_bp"] > cleaned["diastolic_bp"])
            & cleaned["height"].between(140, 210, inclusive="both")
            & cleaned["weight"].between(40, 200, inclusive="both")
        )
        cleaned = cleaned.loc[valid_mask].copy()

        # Engineer 4 clinical features
        cleaned["age_years"] = (cleaned["age"] // 365.25).astype(int)
        cleaned["bmi"] = (cleaned["weight"] / ((cleaned["height"] / 100) ** 2)).round(2)
        cleaned["pulse_pressure"] = cleaned["systolic_bp"] - cleaned["diastolic_bp"]
        cleaned["map"] = (cleaned["diastolic_bp"] + (cleaned["pulse_pressure"] / 3.0)).round(2)

        # Drop raw id and raw age (days), preserving canonical column order
        cleaned = cleaned.drop(columns=["id", "age"])
        cleaned = cleaned.loc[:, list(CANONICAL_COLUMNS)].reset_index(drop=True)
        return cleaned


def prepare_dataset(input_path: Path, output_path: Path) -> CleaningStats:
    """Execute Phase 1 data cleaning, validation, and persistence."""
    adapter = CardioTrainAdapter(validator=CanonicalMedicalSchemaValidator())
    raw_df = adapter.load_raw(input_path)
    cleaned_df = adapter.transform(raw_df)
    report = adapter.validate(cleaned_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    raw_rows = len(raw_df)
    clean_rows = len(cleaned_df)
    dropped_rows = raw_rows - clean_rows
    counts = cleaned_df["cardio_target"].value_counts().sort_index()
    target_balance = {int(k): int(v) for k, v in counts.items()}

    return CleaningStats(
        raw_rows=raw_rows,
        dropped_rows=dropped_rows,
        clean_rows=clean_rows,
        validation_report=report,
        target_balance=target_balance,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for input and output dataset paths."""
    parser = argparse.ArgumentParser(
        description="VascuVision Phase 1: Validate, clean, and engineer clinical features."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to raw semicolon-delimited cardio_train.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to save the cleaned canonical CSV dataset",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    stats = prepare_dataset(args.input, args.output)

    print("=== VascuVision Phase 1: Data Preparation Summary ===")
    print(f"Input file      : {args.input}")
    print(f"Output file     : {args.output}")
    print(f"Total raw rows  : {stats.raw_rows:,}")
    print(f"Dropped rows    : {stats.dropped_rows:,}")
    print(f"Final clean rows: {stats.clean_rows:,}")
    print(f"Feature count   : {stats.validation_report.column_count - 1} (+ 1 target)")
    print(f"Null count      : {stats.validation_report.null_count}")
    print(f"Negative values : {stats.validation_report.negative_value_count}")
    print("Target balance (cardio_target):")
    for label, count in stats.target_balance.items():
        pct = (count / stats.clean_rows) * 100.0 if stats.clean_rows else 0.0
        print(f"  {label}: {count:,} ({pct:.2f}%)")


if __name__ == "__main__":
    main()
