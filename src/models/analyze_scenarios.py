from pathlib import Path

import joblib
import pandas as pd

from src.features.build_features import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
RAW_PATH = ROOT / "data" / "raw" / "transactions.csv"
MODEL_PATH = ROOT / "models" / "best_validation_candidate.joblib"

THRESHOLD = 0.50


def main():
    validation = pd.read_csv(
        DATA_DIR / "features_validation.csv"
    )

    raw = pd.read_csv(
        RAW_PATH,
        usecols=[
            "TRANSACTION_ID",
            "TX_AMOUNT",
            "TX_FRAUD",
            "TX_FRAUD_SCENARIO",
        ],
    )

    model = joblib.load(MODEL_PATH)

    X = validation[FEATURE_COLUMNS].astype(float)
    scores = model.predict_proba(X)[:, 1]

    analysis = validation[
        ["TRANSACTION_ID", "TX_FRAUD"]
    ].copy()

    analysis["FRAUD_SCORE"] = scores
    analysis["PREDICTION"] = (
        analysis["FRAUD_SCORE"] >= THRESHOLD
    ).astype(int)

    analysis = analysis.merge(
        raw,
        on=["TRANSACTION_ID", "TX_FRAUD"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_RAW"),
    )

    if analysis["TX_FRAUD_SCENARIO"].isna().any():
        raise ValueError(
            "Some validation transactions lack scenario labels."
        )

    frauds = analysis[analysis["TX_FRAUD"] == 1].copy()

    print("FRAUD SCENARIO DIAGNOSTICS")
    print("=" * 75)
    print(
        "Validation only; scenario labels are diagnostic, "
        "not model inputs.\n"
    )

    summary = frauds.groupby("TX_FRAUD_SCENARIO").agg(
        fraud_count=("TRANSACTION_ID", "size"),
        detected=("PREDICTION", "sum"),
        median_score=("FRAUD_SCORE", "median"),
        mean_fraud_amount=("TX_AMOUNT", "mean"),
    )

    summary["missed"] = (
        summary["fraud_count"] - summary["detected"]
    )
    summary["recall"] = (
        summary["detected"] / summary["fraud_count"]
    )

    print(
        summary[
            [
                "fraud_count",
                "detected",
                "missed",
                "recall",
                "median_score",
                "mean_fraud_amount",
            ]
        ].to_string(
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print(f"\nTotal validation frauds: {len(frauds)}")
    print(f"Threshold: {THRESHOLD}")


if __name__ == "__main__":
    main()
    