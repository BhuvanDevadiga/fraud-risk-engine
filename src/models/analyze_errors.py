from pathlib import Path

import joblib
import pandas as pd

from src.features.build_features import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "best_validation_candidate.joblib"
OUTPUT_PATH = ROOT / "data" / "metadata" / "validation_error_analysis.csv"

THRESHOLD = 0.50


def main():
    df = pd.read_csv(DATA_DIR / "features_validation.csv")
    model = joblib.load(MODEL_PATH)

    X = df[FEATURE_COLUMNS].astype(float)
    y = df["TX_FRAUD"].astype(int)

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    # Identify each transaction's outcome.
    df["FRAUD_SCORE"] = probabilities
    df["PREDICTION"] = predictions

    df["OUTCOME"] = "TN"
    df.loc[(y == 1) & (predictions == 1), "OUTCOME"] = "TP"
    df.loc[(y == 0) & (predictions == 1), "OUTCOME"] = "FP"
    df.loc[(y == 1) & (predictions == 0), "OUTCOME"] = "FN"

    print("\nTOP RANDOM FOREST FEATURES")
    print("-" * 55)

    importance = pd.Series(
        model.feature_importances_,
        index=FEATURE_COLUMNS,
    ).sort_values(ascending=False)

    print(importance.to_string(float_format=lambda value: f"{value:.4f}"))

    print("\nVALIDATION ERROR BREAKDOWN")
    print("-" * 55)

    print(
        df["OUTCOME"]
        .value_counts()
        .reindex(["TP", "FP", "FN", "TN"], fill_value=0)
        .to_string()
    )

    # Compare transaction characteristics across error groups.
    inspect_columns = [
        "TX_AMOUNT",
        "TX_HOUR",
        "CUSTOMER_PREV_TX_COUNT",
        "CUSTOMER_PREV_AMOUNT_MEAN",
        "TERMINAL_PREV_TX_COUNT",
        "TERMINAL_PREV_AMOUNT_MEAN",
    ]

    print("\nMEDIAN FEATURE VALUES BY OUTCOME")
    print("-" * 75)

    print(
        df.groupby("OUTCOME")[inspect_columns]
        .median()
        .reindex(["TP", "FP", "FN", "TN"])
        .round(2)
        .to_string()
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved transaction-level analysis to: {OUTPUT_PATH}")
    print("Validation data only; test data untouched.")


if __name__ == "__main__":
    main()