"""Phase 2B: Leak-free A/B Model Training & Evaluation for VascuVision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.enrich_data import ENRICHED_FEATURES  # noqa: E402
from src.schema import CANONICAL_FEATURES, TARGET_COLUMN  # noqa: E402


DEFAULT_INPUT_PATH = Path("data/processed/cardio_enriched.csv")
DEFAULT_MODELS_DIR = Path("models")

MODEL_A_FEATURES: list[str] = list(CANONICAL_FEATURES)
MODEL_B_FEATURES: list[str] = list(ENRICHED_FEATURES)

MODEL_A_CONTINUOUS_FEATURES: list[str] = [
    "age_years",
    "height",
    "weight",
    "bmi",
    "systolic_bp",
    "diastolic_bp",
    "pulse_pressure",
    "map",
]

MODEL_B_CONTINUOUS_FEATURES: list[str] = [
    *MODEL_A_CONTINUOUS_FEATURES,
    "heart_rate",
]


def scale_continuous_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    continuous_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit StandardScaler ONLY on X_train continuous columns and leave binary/OHE unscaled."""
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
    X_test_scaled[continuous_cols] = scaler.transform(X_test[continuous_cols])
    return X_train_scaled, X_test_scaled, scaler


def evaluate_classifier(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float | int]:
    """Compute Accuracy, Precision, Recall, F1-Score, ROC-AUC, and False Negatives."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    false_negatives = int(cm[1, 0])

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "false_negatives": false_negatives,
    }


def train_and_evaluate(input_path: Path, models_dir: Path, random_state: int = 42) -> dict[str, Any]:
    """Train Model A (14-feature baseline) and Model B (23-feature enriched) and save artifacts."""
    df = pd.read_csv(input_path)
    X_full = df[MODEL_B_FEATURES]
    y = df[TARGET_COLUMN].astype(int)

    # Single stratified 80/20 split shared identically by Model A and Model B
    X_train_b_raw, X_test_b_raw, y_train, y_test = train_test_split(
        X_full,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    X_train_a_raw = X_train_b_raw[MODEL_A_FEATURES]
    X_test_a_raw = X_test_b_raw[MODEL_A_FEATURES]

    # Leak-free selective scaling
    X_train_a, X_test_a, _ = scale_continuous_features(
        X_train_a_raw, X_test_a_raw, MODEL_A_CONTINUOUS_FEATURES
    )
    X_train_b, X_test_b, scaler_b = scale_continuous_features(
        X_train_b_raw, X_test_b_raw, MODEL_B_CONTINUOUS_FEATURES
    )

    # --- Model A (Baseline, 14 features) ---
    lr_a = LogisticRegression(max_iter=1000, random_state=random_state)
    rf_a = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=random_state)
    xgb_a = XGBClassifier(random_state=random_state, eval_metric="logloss", n_jobs=-1)

    ensemble_a = VotingClassifier(
        estimators=[("logistic_regression", lr_a), ("random_forest", rf_a), ("xgboost", xgb_a)],
        voting="soft",
        n_jobs=-1,
    )
    ensemble_a.fit(X_train_a, y_train)

    model_a_metrics = {
        "logistic_regression": evaluate_classifier(
            ensemble_a.named_estimators_["logistic_regression"], X_test_a, y_test
        ),
        "random_forest": evaluate_classifier(
            ensemble_a.named_estimators_["random_forest"], X_test_a, y_test
        ),
        "xgboost": evaluate_classifier(
            ensemble_a.named_estimators_["xgboost"], X_test_a, y_test
        ),
        "soft_voting_ensemble": evaluate_classifier(ensemble_a, X_test_a, y_test),
    }

    # --- Model B (Production Enriched, 23 features) ---
    model_b = XGBClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    model_b.fit(X_train_b, y_train)
    model_b_metrics = evaluate_classifier(model_b, X_test_b, y_test)

    raw_importances = model_b.feature_importances_
    feature_importances = dict(
        sorted(
            ((feat, round(float(imp), 6)) for feat, imp in zip(MODEL_B_FEATURES, raw_importances)),
            key=lambda item: item[1],
            reverse=True,
        )
    )

    # Persist artifacts
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler_b, models_dir / "scaler.joblib")
    joblib.dump(model_b, models_dir / "best_model.joblib")
    joblib.dump(ensemble_a, models_dir / "cardio_ensemble.joblib")

    metrics_payload: dict[str, Any] = {
        "split": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train_b)),
            "test_rows": int(len(X_test_b)),
            "test_size": 0.2,
            "random_state": random_state,
            "stratified": True,
        },
        "model_a": {
            "feature_count": len(MODEL_A_FEATURES),
            "features": MODEL_A_FEATURES,
            "continuous_features": MODEL_A_CONTINUOUS_FEATURES,
            "models": model_a_metrics,
        },
        "model_b": {
            "feature_count": len(MODEL_B_FEATURES),
            "model_type": "XGBClassifier",
            "metrics": model_b_metrics,
        },
        "feature_names": MODEL_B_FEATURES,
        "continuous_features": MODEL_B_CONTINUOUS_FEATURES,
        "feature_importances": feature_importances,
    }

    with (models_dir / "model_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def print_leaderboard(metrics_payload: dict[str, Any]) -> None:
    """Print the Model A vs. Model B evaluation leaderboard."""
    rows: list[tuple[str, str, dict[str, float | int]]] = [
        ("Model A (14f)", "Logistic Regression", metrics_payload["model_a"]["models"]["logistic_regression"]),
        ("Model A (14f)", "Random Forest", metrics_payload["model_a"]["models"]["random_forest"]),
        ("Model A (14f)", "XGBoost", metrics_payload["model_a"]["models"]["xgboost"]),
        ("Model A (14f)", "Soft Voting Ensemble", metrics_payload["model_a"]["models"]["soft_voting_ensemble"]),
        ("Model B (23f)", "Production XGBoost", metrics_payload["model_b"]["metrics"]),
    ]

    print("\n=== VascuVision A/B Model Leaderboard ===")
    header = (
        f"{'Cohort':<15} | {'Model':<22} | {'Acc':>7} | {'Prec':>7} | "
        f"{'Recall':>7} | {'F1':>7} | {'ROC-AUC':>7} | {'FN':>6}"
    )
    print(header)
    print("-" * len(header))
    for cohort, name, m in rows:
        print(
            f"{cohort:<15} | {name:<22} | {m['accuracy']:>7.4f} | {m['precision']:>7.4f} | "
            f"{m['recall']:>7.4f} | {m['f1_score']:>7.4f} | {m['roc_auc']:>7.4f} | {m['false_negatives']:>6d}"
        )

    ens_fn = metrics_payload["model_a"]["models"]["soft_voting_ensemble"]["false_negatives"]
    prod_fn = metrics_payload["model_b"]["metrics"]["false_negatives"]
    ens_auc = metrics_payload["model_a"]["models"]["soft_voting_ensemble"]["roc_auc"]
    prod_auc = metrics_payload["model_b"]["metrics"]["roc_auc"]
    print(
        f"\nModel B vs Model A Soft Ensemble: "
        f"ROC-AUC {ens_auc:.4f} -> {prod_auc:.4f} ({prod_auc - ens_auc:+.4f}), "
        f"False Negatives {ens_fn} -> {prod_fn} ({prod_fn - ens_fn:+d})"
    )

    print("\nTop 10 Model B Feature Importances:")
    for idx, (feat, imp) in enumerate(list(metrics_payload["feature_importances"].items())[:10], start=1):
        print(f"  {idx:>2}. {feat:<22} {imp:.6f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="VascuVision Phase 2B: Train Model A (baseline) and Model B (production enriched)."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    payload = train_and_evaluate(args.input, args.models_dir, random_state=args.seed)
    print_leaderboard(payload)


if __name__ == "__main__":
    main()
