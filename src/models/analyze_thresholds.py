from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import precision_score, recall_score, f1_score

from src.features.build_features import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "best_validation_candidate.joblib"


def main():
    validation = pd.read_csv(
        DATA_DIR / "features_validation.csv"
    )

    X_val = validation[FEATURE_COLUMNS].astype(float)
    y_val = validation["TX_FRAUD"].astype(int)

    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba(X_val)[:, 1]

    print("RANDOM FOREST — VALIDATION THRESHOLD ANALYSIS")
    print("-" * 90)
    print(
        f"{'Threshold':>10} {'Precision':>11} {'Recall':>10} "
        f"{'F1':>9} {'TP':>7} {'FP':>7} {'FN':>7} {'Flagged':>9}"
    )

    for threshold in [
        0.05, 0.10, 0.15, 0.20, 0.25,
        0.30, 0.35, 0.40, 0.45, 0.50
    ]:
        predictions = (probabilities >= threshold).astype(int)

        tp = int(((predictions == 1) & (y_val == 1)).sum())
        fp = int(((predictions == 1) & (y_val == 0)).sum())
        fn = int(((predictions == 0) & (y_val == 1)).sum())

        precision = precision_score(
            y_val, predictions, zero_division=0
        )
        recall = recall_score(
            y_val, predictions, zero_division=0
        )
        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        print(
            f"{threshold:>10.2f} "
            f"{precision:>11.3f} "
            f"{recall:>10.3f} "
            f"{f1:>9.3f} "
            f"{tp:>7,} "
            f"{fp:>7,} "
            f"{fn:>7,} "
            f"{int(predictions.sum()):>9,}"
        )

    print("\nAnalysis complete. Validation data only; test data untouched.")


if __name__ == "__main__":
    main()