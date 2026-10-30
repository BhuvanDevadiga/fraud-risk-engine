import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MODEL_DIR = PROJECT_ROOT / "models"

TARGET = "TX_FRAUD"
THRESHOLD = 0.50


def load_split(name: str):
    path = DATA_DIR / f"features_{name}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    df = pd.read_csv(path)

    required = set(FEATURE_COLUMNS) | {TARGET}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} split is missing columns: {sorted(missing)}"
        )

    X = df[FEATURE_COLUMNS].astype(float)
    y = df[TARGET].astype(int)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(f"{name} features contain invalid numeric values.")

    if not y.isin([0, 1]).all():
        raise ValueError(f"{name} labels must be binary.")

    return X, y


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    models = {
        "Dummy Classifier": DummyClassifier(strategy="prior"),

        "Logistic Regression": Pipeline(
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
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    fitted_models = {}

    print("MODEL COMPARISON")
    print("=" * 75)
    print(f"Training rows:   {len(X_train):,}")
    print(f"Validation rows: {len(X_val):,}")
    print(f"Training fraud rate:   {y_train.mean():.3%}")
    print(f"Validation fraud rate: {y_val.mean():.3%}")
    print("\nTraining and evaluating models...\n")

    for name, model in models.items():
        start = time.perf_counter()

        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= THRESHOLD).astype(int)

        elapsed = time.perf_counter() - start

        result = {
            "model": name,
            "average_precision": average_precision_score(
                y_val, probabilities
            ),
            "roc_auc": roc_auc_score(y_val, probabilities),
            "precision_at_050": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall_at_050": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1_at_050": f1_score(
                y_val, predictions, zero_division=0
            ),
            "flagged_transactions_at_050": int(predictions.sum()),
            "training_seconds": round(elapsed, 2),
        }

        results.append(result)
        fitted_models[name] = model

        print(f"{name}")
        print(f"  Average Precision: {result['average_precision']:.4f}")
        print(f"  ROC-AUC:           {result['roc_auc']:.4f}")
        print(f"  Precision @ 0.50:  {result['precision_at_050']:.4f}")
        print(f"  Recall @ 0.50:     {result['recall_at_050']:.4f}")
        print(f"  F1 @ 0.50:         {result['f1_at_050']:.4f}")
        print(
            "  Transactions flagged @ 0.50: "
            f"{result['flagged_transactions_at_050']:,}"
        )
        print(f"  Fit + evaluation time: {elapsed:.2f}s\n")

    results_df = pd.DataFrame(results).sort_values(
        "average_precision", ascending=False
    )

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results_path = METADATA_DIR / "model_comparison_results.csv"
    results_df.to_csv(results_path, index=False)

    # Save the highest Average Precision model on validation.
    # This is a provisional candidate, not final test-set validation.
    best_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_name]
    best_path = MODEL_DIR / "best_validation_candidate.joblib"
    joblib.dump(best_model, best_path)

    print("=" * 75)
    print("SUMMARY — RANKED BY VALIDATION AVERAGE PRECISION")
    print(
        results_df[
            [
                "model",
                "average_precision",
                "roc_auc",
                "precision_at_050",
                "recall_at_050",
                "flagged_transactions_at_050",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print(f"\nBest validation candidate: {best_name}")
    print(f"Comparison saved to: {results_path}")
    print(f"Candidate model saved to: {best_path}")
    print("\nThe test dataset was not loaded or evaluated.")


if __name__ == "__main__":
    main()