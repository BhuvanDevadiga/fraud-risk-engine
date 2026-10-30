
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

MODEL_PATH = Path("models/best_validation_candidate.joblib")
TEST_PATH = Path("data/processed/features_test.csv")
OUTPUT_PATH = Path("data/metadata/test_metrics.json")

FEATURE_COLUMNS = [
    "TX_AMOUNT",
    "TX_HOUR",
    "TX_DAY_OF_WEEK",
    "TX_IS_WEEKEND",
    "CUSTOMER_PREV_TX_COUNT",
    "CUSTOMER_PREV_AMOUNT_MEAN",
    "CUSTOMER_SECONDS_SINCE_PREV_TX",
    "TERMINAL_PREV_TX_COUNT",
    "TERMINAL_PREV_AMOUNT_MEAN",
    "TERMINAL_SECONDS_SINCE_PREV_TX",
]

TARGET = "TX_FRAUD"
THRESHOLD = 0.50


def main():
    model = joblib.load(MODEL_PATH)
    test = pd.read_csv(TEST_PATH)

    X_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET].astype(int)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "evaluation_split": "test",
        "threshold": THRESHOLD,
        "test_transactions": int(len(test)),
        "test_fraud_count": int(y_test.sum()),
        "test_fraud_rate": float(y_test.mean()),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "flagged_transactions": int(predictions.sum()),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(metrics, indent=2))

    print("\nFINAL TEST-SET EVALUATION")
    print("=" * 45)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"\nSaved metrics to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
