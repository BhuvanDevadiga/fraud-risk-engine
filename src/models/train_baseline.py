import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MODEL_DIR = PROJECT_ROOT / "models"

TARGET = "TX_FRAUD"


def load_split(name: str):
    path = DATA_DIR / f"features_{name}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    df = pd.read_csv(path)

    required_columns = set(FEATURE_COLUMNS) | {TARGET}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"{name} split is missing columns: {sorted(missing)}")

    X = df[FEATURE_COLUMNS].astype(float)
    y = df[TARGET].astype(int)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(f"{name} features contain NaN or infinite values.")

    if not y.isin([0, 1]).all():
        raise ValueError(f"{name} labels must be binary: 0 or 1.")

    return X, y


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    # The test split is deliberately not loaded or evaluated here.
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    print("Training Logistic Regression baseline...")
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    print("\nVALIDATION RESULTS")
    print("-" * 55)
    print(f"Training rows:       {len(X_train):,}")
    print(f"Validation rows:     {len(X_val):,}")
    print(f"Training fraud rate: {y_train.mean():.3%}")
    print(f"Validation fraud rate: {y_val.mean():.3%}")
    print(f"Average Precision:   {average_precision_score(y_val, probabilities):.4f}")
    print(f"ROC-AUC:             {roc_auc_score(y_val, probabilities):.4f}")

    print("\nTHRESHOLD COMPARISON")
    print("-" * 85)
    print(f"{'Threshold':>10} {'Precision':>12} {'Recall':>12} {'F1':>10} {'Flagged':>10} {'Flag rate':>12}")

    for threshold in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_val, predictions, zero_division=0
        )
        recall = recall_score(
            y_val, predictions, zero_division=0
        )
        f1 = f1_score(
            y_val, predictions, zero_division=0
        )
        flagged = int(predictions.sum())
        flag_rate = flagged / len(predictions)

        print(
            f"{threshold:>10.2f} "
            f"{precision:>12.4f} "
            f"{recall:>12.4f} "
            f"{f1:>10.4f}"
            f"{flagged:>10,} "
            f"{flag_rate:>11.2%}"
        )

    predictions = (probabilities >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    print("\nCONFUSION MATRIX AT THRESHOLD 0.50")
    print(f"True negatives:  {tn:,}")
    print(f"False positives: {fp:,}")
    print(f"False negatives: {fn:,}")
    print(f"True positives:  {tp:,}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "logistic_regression_baseline.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "model": "LogisticRegression",
        "class_weight": "balanced",
        "random_state": 42,
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "feature_columns": FEATURE_COLUMNS,
        "validation_average_precision": float(
            average_precision_score(y_val, probabilities)
        ),
        "validation_roc_auc": float(
            roc_auc_score(y_val, probabilities)
        ),
        "evaluation_threshold": 0.50,
        "test_split_used": False,
    }

    metadata_path = METADATA_DIR / "baseline_validation_metrics.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved model: {model_path}")
    print(f"Saved metrics: {metadata_path}")
    print("\nBaseline training completed.")


if __name__ == "__main__":
    main()