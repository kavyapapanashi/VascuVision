"""Phase 2A: Clinical symptom and history enrichment for VascuVision."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import (  # noqa: E402
    CANONICAL_FEATURES,
    TARGET_COLUMN,
    CanonicalMedicalSchemaValidator,
)


DEFAULT_INPUT_PATH = Path("data/processed/cardio_cleaned.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/cardio_enriched.csv")

ENRICHED_CLINICAL_FEATURES: tuple[str, ...] = (
    "heart_rate",
    "shortness_of_breath",
    "chronic_fatigue",
    "dizziness",
    "family_history",
    "chest_pain_0",
    "chest_pain_1",
    "chest_pain_2",
    "chest_pain_3",
)

ENRICHED_FEATURES: tuple[str, ...] = (*CANONICAL_FEATURES, *ENRICHED_CLINICAL_FEATURES)
ENRICHED_COLUMNS: tuple[str, ...] = (*ENRICHED_FEATURES, TARGET_COLUMN)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def enrich_clinical_features(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Add 6 correlated clinical symptom/history features (OHE chest_pain -> 9 columns)."""
    np.random.seed(seed)
    enriched = df.copy()
    n = len(enriched)

    target = enriched[TARGET_COLUMN].to_numpy(dtype=float)
    age_z = (enriched["age_years"].to_numpy(dtype=float) - 53.0) / 7.0
    bmi_z = (enriched["bmi"].to_numpy(dtype=float) - 27.0) / 5.0
    sbp_z = (enriched["systolic_bp"].to_numpy(dtype=float) - 126.0) / 16.0
    pp_z = (enriched["pulse_pressure"].to_numpy(dtype=float) - 45.0) / 12.0
    chol_high = (enriched["cholesterol"].to_numpy(dtype=float) > 1).astype(float)
    gluc_high = (enriched["glucose"].to_numpy(dtype=float) > 1).astype(float)
    smoke = enriched["smoke"].to_numpy(dtype=float)
    active = enriched["active"].to_numpy(dtype=float)

    # 1. Resting heart rate (55-120 BPM), elevated with CVD, BP, BMI; lower when active
    hr_mean = (
        69.0
        + 10.5 * target
        + 2.4 * sbp_z
        + 1.8 * bmi_z
        + 1.0 * age_z
        - 3.2 * active
        + 1.5 * smoke
    )
    heart_rate = hr_mean + np.random.normal(0.0, 6.5, size=n)
    enriched["heart_rate"] = np.clip(heart_rate, 55.0, 120.0).round(1)

    # 2. Shortness of breath (0/1)
    sob_logit = -1.85 + 1.45 * target + 0.40 * bmi_z + 0.30 * age_z + 0.35 * smoke + 0.25 * sbp_z
    enriched["shortness_of_breath"] = np.random.binomial(1, _sigmoid(sob_logit)).astype(int)

    # 3. Chronic fatigue (0/1)
    fatigue_logit = (
        -1.65 + 1.25 * target + 0.35 * age_z + 0.30 * bmi_z + 0.35 * gluc_high - 0.35 * active
    )
    enriched["chronic_fatigue"] = np.random.binomial(1, _sigmoid(fatigue_logit)).astype(int)

    # 4. Dizziness (0/1)
    dizz_logit = -2.20 + 1.15 * target + 0.40 * sbp_z + 0.35 * pp_z + 0.25 * age_z
    enriched["dizziness"] = np.random.binomial(1, _sigmoid(dizz_logit)).astype(int)

    # 5. Family history of cardiovascular disease (0/1)
    fh_logit = -1.35 + 1.05 * target + 0.40 * chol_high + 0.25 * sbp_z
    enriched["family_history"] = np.random.binomial(1, _sigmoid(fh_logit)).astype(int)

    # 6. Chest pain category (0=none, 1=non-anginal, 2=atypical angina, 3=typical angina)
    risk_score = 1.35 * target + 0.30 * sbp_z + 0.25 * chol_high + 0.20 * age_z + 0.15 * smoke
    logits = np.column_stack(
        [
            1.60 - 1.15 * risk_score,   # 0: asymptomatic
            0.25 + 0.15 * risk_score,   # 1: non-anginal
            -0.55 + 0.65 * risk_score,  # 2: atypical angina
            -1.45 + 1.15 * risk_score,  # 3: typical angina
        ]
    )
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    cum_probs = probs.cumsum(axis=1)
    u = np.random.random(size=(n, 1))
    chest_pain = (u > cum_probs).sum(axis=1).astype(int)

    for cp_val in range(4):
        enriched[f"chest_pain_{cp_val}"] = (chest_pain == cp_val).astype(int)

    enriched = enriched.loc[:, list(ENRICHED_COLUMNS)].reset_index(drop=True)
    return enriched


def run_enrichment(input_path: Path, output_path: Path, seed: int = 42) -> pd.DataFrame:
    """Load cleaned dataset, enrich with clinical features, validate, and save."""
    df = pd.read_csv(input_path)
    enriched_df = enrich_clinical_features(df, seed=seed)

    validator = CanonicalMedicalSchemaValidator(required_columns=ENRICHED_COLUMNS)
    report = validator.validate(enriched_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(output_path, index=False)

    print("=== VascuVision Phase 2A: Clinical Enrichment Summary ===")
    print(f"Input file      : {input_path}")
    print(f"Output file     : {output_path}")
    print(f"Rows            : {report.row_count:,}")
    print(f"Features        : {report.column_count - 1} (+ 1 target)")
    print(f"Null count      : {report.null_count}")
    print(f"Negative values : {report.negative_value_count}")
    return enriched_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="VascuVision Phase 2A: Enrich cleaned dataset with clinical features."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_enrichment(args.input, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
