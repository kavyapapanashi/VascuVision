"""Standalone statistical validation for VascuVision (5-Fold CV & McNemar's Test)."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import TARGET_COLUMN  # noqa: E402
from src.train_models import (  # noqa: E402
    DEFAULT_INPUT_PATH,
    MODEL_B_CONTINUOUS_FEATURES,
    MODEL_B_FEATURES,
    scale_continuous_features,
)


DEFAULT_REPORT_PATH = Path("tests/validation_report.txt")
BOX_WIDTH = 96


def build_production_xgb(random_state: int = 42) -> XGBClassifier:
    """Instantiate Production XGBoost (Model B) with exact hyperparameters from src/train_models.py."""
    return XGBClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )


def box_header(title: str, width: int = BOX_WIDTH) -> list[str]:
    """Return a clean bordered section header."""
    inner = width - 2
    border = "+" + "=" * inner + "+"
    return [border, f"| {title:<{inner - 1}}|", border]


def box_block(lines: list[str], title: str | None = None, width: int = BOX_WIDTH) -> list[str]:
    """Wrap content lines in a clean ASCII box."""
    inner = width - 2
    out: list[str] = []
    if title:
        out.extend(box_header(title, width=width))
    else:
        out.append("+" + "-" * inner + "+")
    for line in lines:
        out.append(f"| {line:<{inner - 1}}|")
    out.append("+" + "-" * inner + "+")
    return out


def run_stratified_kfold_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[dict[str, float]]:
    """Run leak-free Stratified K-Fold cross-validation for Production XGBoost."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_results: list[dict[str, float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train_raw = X.iloc[train_idx]
        X_val_raw = X.iloc[val_idx]
        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        X_train, X_val, _ = scale_continuous_features(
            X_train_raw, X_val_raw, MODEL_B_CONTINUOUS_FEATURES
        )

        model = build_production_xgb(random_state=random_state)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        fold_results.append(
            {
                "fold": float(fold_idx),
                "accuracy": float(accuracy_score(y_val, y_pred)),
                "precision": float(precision_score(y_val, y_pred)),
                "recall": float(recall_score(y_val, y_pred)),
                "f1_score": float(f1_score(y_val, y_pred)),
                "roc_auc": float(roc_auc_score(y_val, y_proba)),
            }
        )

    return fold_results


def run_mcnemar_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compare baseline Logistic Regression vs. Production XGBoost via McNemar's test."""
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train, X_test, _ = scale_continuous_features(
        X_train_raw, X_test_raw, MODEL_B_CONTINUOUS_FEATURES
    )

    baseline_lr = LogisticRegression(max_iter=1000, random_state=random_state)
    baseline_lr.fit(X_train, y_train)

    prod_xgb = build_production_xgb(random_state=random_state)
    prod_xgb.fit(X_train, y_train)

    lr_pred = baseline_lr.predict(X_test)
    xgb_pred = prod_xgb.predict(X_test)
    y_true = y_test.to_numpy()

    lr_correct = lr_pred == y_true
    xgb_correct = xgb_pred == y_true

    both_correct = int(np.sum(lr_correct & xgb_correct))
    only_baseline_correct = int(np.sum(lr_correct & ~xgb_correct))
    only_xgb_correct = int(np.sum(~lr_correct & xgb_correct))
    both_wrong = int(np.sum(~lr_correct & ~xgb_correct))
    total_discordant = only_baseline_correct + only_xgb_correct

    if total_discordant == 0:
        statistic = 0.0
        p_value = 1.0
        method = "Chi-Square (continuity-corrected)"
    elif total_discordant < 25:
        statistic = float(min(only_baseline_correct, only_xgb_correct))
        p_value = float(binomtest(int(statistic), n=total_discordant, p=0.5).pvalue)
        method = "Exact Binomial"
    else:
        statistic = float(
            ((abs(only_baseline_correct - only_xgb_correct) - 1.0) ** 2) / total_discordant
        )
        p_value = float(chi2.sf(statistic, df=1))
        method = "Chi-Square (Edwards continuity correction)"

    return {
        "test_rows": int(len(y_test)),
        "lr_accuracy": float(accuracy_score(y_true, lr_pred)),
        "xgb_accuracy": float(accuracy_score(y_true, xgb_pred)),
        "both_correct": both_correct,
        "only_baseline_correct": only_baseline_correct,
        "only_xgb_correct": only_xgb_correct,
        "both_wrong": both_wrong,
        "total_discordant": total_discordant,
        "statistic": statistic,
        "p_value": p_value,
        "method": method,
        "significant": p_value < 0.05,
    }


def format_p_value(p_value: float) -> str:
    """Format p-value clearly even when extremely small."""
    if p_value < 1e-4:
        return f"{p_value:.4e} (< 0.0001)"
    return f"{p_value:.6f}"


def generate_validation_report(input_path: Path, report_path: Path) -> str:
    """Run all statistical validations, format screenshot-ready report, and save to disk."""
    df = pd.read_csv(input_path)
    X = df[MODEL_B_FEATURES]
    y = df[TARGET_COLUMN].astype(int)

    fold_results = run_stratified_kfold_cv(X, y, n_splits=5, random_state=42)
    mcnemar = run_mcnemar_test(X, y, test_size=0.2, random_state=42)

    metric_keys = ("accuracy", "precision", "recall", "f1_score", "roc_auc")
    means = {k: float(np.mean([f[k] for f in fold_results])) for k in metric_keys}
    stds = {k: float(np.std([f[k] for f in fold_results], ddof=1)) for k in metric_keys}

    lines: list[str] = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.extend(
        box_block(
            [
                f"Generated : {timestamp}",
                f"Dataset   : {input_path.as_posix()} ({len(df):,} records)",
                f"Schema    : {len(MODEL_B_FEATURES)} features ({len(MODEL_B_CONTINUOUS_FEATURES)} continuous scaled leak-free)",
            ],
            title="VASCUVISION STATISTICAL MODEL VALIDATION REPORT",
        )
    )
    lines.append("")

    # PART 1: Stratified 5-Fold CV
    lines.extend(box_header("PART 1: STRATIFIED 5-FOLD CROSS-VALIDATION (XGBoost)"))
    cv_header = (
        f"| {'Fold':<12} | {'Accuracy':>13} | {'Precision':>13} | "
        f"{'Recall':>13} | {'F1-Score':>13} | {'ROC-AUC':>13} |"
    )
    cv_sep = "+" + "-" * 14 + "+" + ("-" * 15 + "+") * 5
    lines.append(cv_header)
    lines.append(cv_sep)
    for row in fold_results:
        lines.append(
            f"| {'Fold ' + str(int(row['fold'])):<12} | "
            f"{row['accuracy']:>13.4f} | {row['precision']:>13.4f} | "
            f"{row['recall']:>13.4f} | {row['f1_score']:>13.4f} | {row['roc_auc']:>13.4f} |"
        )
    lines.append(cv_sep)
    lines.append(
        f"| {'Mean':<12} | "
        f"{means['accuracy']:>13.4f} | {means['precision']:>13.4f} | "
        f"{means['recall']:>13.4f} | {means['f1_score']:>13.4f} | {means['roc_auc']:>13.4f} |"
    )
    lines.append(
        f"| {'Std Dev':<12} | "
        f"{stds['accuracy']:>13.4f} | {stds['precision']:>13.4f} | "
        f"{stds['recall']:>13.4f} | {stds['f1_score']:>13.4f} | {stds['roc_auc']:>13.4f} |"
    )
    mean_std_strs = {
        k: f"{means[k]:.3f}+/-{stds[k]:.3f}" for k in metric_keys
    }
    lines.append(
        f"| {'Mean +/- Std':<12} | "
        f"{mean_std_strs['accuracy']:>13} | "
        f"{mean_std_strs['precision']:>13} | "
        f"{mean_std_strs['recall']:>13} | "
        f"{mean_std_strs['f1_score']:>13} | "
        f"{mean_std_strs['roc_auc']:>13} |"
    )
    lines.append(cv_sep)
    lines.append("")

    # PART 2: McNemar's Statistical Significance Test
    sig_verdict = (
        "YES - STATISTICALLY SIGNIFICANT (p < 0.05)"
        if mcnemar["significant"]
        else "NO - NOT STATISTICALLY SIGNIFICANT (p >= 0.05)"
    )
    lines.extend(box_header("PART 2: MCNEMAR'S STATISTICAL SIGNIFICANCE TEST"))
    lines.extend(
        box_block(
            [
                f"Evaluation Split : Held-out 20% stratified test set ({mcnemar['test_rows']:,} records, seed=42)",
                f"Baseline Model   : Logistic Regression (23 features) | Accuracy = {mcnemar['lr_accuracy']:.4f}",
                f"Production Model : XGBoost Classifier  (23 features) | Accuracy = {mcnemar['xgb_accuracy']:.4f}",
                "",
                "2x2 McNemar Contingency Matrix:",
                "                                  XGBoost Correct    XGBoost Wrong",
                f"  Baseline LR Correct             {mcnemar['both_correct']:>15,}    {mcnemar['only_baseline_correct']:>13,}",
                f"  Baseline LR Wrong               {mcnemar['only_xgb_correct']:>15,}    {mcnemar['both_wrong']:>13,}",
                "",
                f"Both Correct            : {mcnemar['both_correct']:,}",
                f"Only Baseline Correct   : {mcnemar['only_baseline_correct']:,}",
                f"Only XGBoost Correct    : {mcnemar['only_xgb_correct']:,}",
                f"Both Wrong              : {mcnemar['both_wrong']:,}",
                f"Total Discordant Cases  : {mcnemar['total_discordant']:,}",
                f"Test Method             : {mcnemar['method']}",
                f"McNemar Test Statistic  : {mcnemar['statistic']:.4f}",
                f"p-value                 : {format_p_value(mcnemar['p_value'])}",
                f"Significant Difference  : {sig_verdict}",
            ]
        )
    )
    lines.append("")

    # PART 3: Final Validation Summary
    cv_stable = means["roc_auc"] >= 0.90 and stds["roc_auc"] < 0.02
    overall_passed = len(df) == 68470 and cv_stable and mcnemar["significant"]
    overall_status = "PASSED" if overall_passed else "FAILED"
    mcnemar_summary = (
        "PASS / STATISTICALLY SIGNIFICANT"
        if mcnemar["significant"]
        else "FAIL / NOT SIGNIFICANT"
    )

    lines.extend(
        box_block(
            [
                f"Dataset Size Verified      : {len(df):,} records (23 features + {TARGET_COLUMN})",
                f"5-Fold CV Mean Accuracy    : {means['accuracy']:.4f} +/- {stds['accuracy']:.4f}",
                f"5-Fold CV Mean Recall      : {means['recall']:.4f} +/- {stds['recall']:.4f}",
                f"5-Fold CV Mean ROC-AUC     : {means['roc_auc']:.4f} +/- {stds['roc_auc']:.4f}",
                f"McNemar's Test p-value     : {format_p_value(mcnemar['p_value'])}",
                f"Significance Verdict       : {mcnemar_summary}",
                f"Overall Validation Status  : {overall_status}",
            ],
            title="PART 3: FINAL VALIDATION SUMMARY",
        )
    )

    report_text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="VascuVision Standalone Statistical Validation (5-Fold CV + McNemar's Test)."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report_text = generate_validation_report(args.input, args.report)
    print(report_text, end="")


if __name__ == "__main__":
    main()
