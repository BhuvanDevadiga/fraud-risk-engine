

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "transactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_PATH = OUTPUT_DIR / "split_metadata.json"

TRAIN_END = pd.Timestamp("2018-04-21")
VALIDATION_END = pd.Timestamp("2018-04-26")


def main():
    # 1. Load and validate the source dataset.
    df = pd.read_csv(DATA_PATH, parse_dates=["TX_DATETIME"])

    required_columns = {
        "TRANSACTION_ID",
        "TX_DATETIME",
        "TX_FRAUD",
    }

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError("The source dataset is empty.")

    if df["TX_DATETIME"].isna().any():
        raise ValueError("Missing or invalid transaction timestamps found.")

    if df["TRANSACTION_ID"].isna().any():
        raise ValueError("Missing transaction IDs found.")

    if df["TRANSACTION_ID"].duplicated().any():
        raise ValueError("Duplicate transaction IDs found.")

    if df["TX_FRAUD"].isna().any():
        raise ValueError("Missing fraud labels found.")

    if not set(df["TX_FRAUD"].unique()).issubset({0, 1}):
        raise ValueError("TX_FRAUD must contain only 0 and 1.")

    # 2. Define chronological boundaries.
    dates = df["TX_DATETIME"].dt.normalize()

    train = df.loc[dates < TRAIN_END].copy()

    validation = df.loc[
        (dates >= TRAIN_END) & (dates < VALIDATION_END)
    ].copy()

    test = df.loc[dates >= VALIDATION_END].copy()

    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    # 3. Validate the split before writing any output.
    if any(part.empty for part in splits.values()):
        raise ValueError("At least one split is empty.")

    if sum(len(part) for part in splits.values()) != len(df):
        raise AssertionError("Split row counts do not match source row count.")

    if train["TX_DATETIME"].max() >= validation["TX_DATETIME"].min():
        raise AssertionError("Training and validation periods overlap.")

    if validation["TX_DATETIME"].max() >= test["TX_DATETIME"].min():
        raise AssertionError("Validation and test periods overlap.")

    # 4. Save the splits and their reproducibility metadata.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dataset": "fraud-risk-engine-simulated",
        "split_version": "1.0.0",
        "source_file": "data/raw/transactions.csv",
        "split_method": "chronological",
        "boundaries": {
            "train": f"before {TRAIN_END.date()}",
            "validation": (
                f"{TRAIN_END.date()} through "
                f"{(VALIDATION_END - pd.Timedelta(days=1)).date()}"
            ),
            "test": f"from {VALIDATION_END.date()} onward",
        },
        "splits": {},
    }

    for name, part in splits.items():
        output_path = OUTPUT_DIR / f"{name}.csv"
        part.to_csv(output_path, index=False)

        manifest["splits"][name] = {
            "file": output_path.name,
            "rows": int(len(part)),
            "fraud_count": int(part["TX_FRAUD"].sum()),
            "fraud_rate": float(part["TX_FRAUD"].mean()),
            "first_timestamp": str(part["TX_DATETIME"].min()),
            "last_timestamp": str(part["TX_DATETIME"].max()),
        }

    manifest["total_rows"] = int(len(df))
    manifest["total_frauds"] = int(df["TX_FRAUD"].sum())

    METADATA_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    # 5. Print a summary.
    print("=" * 65)
    print("FRAUD RISK ENGINE - CHRONOLOGICAL DATA SPLIT")
    print("=" * 65)

    for name, part in splits.items():
        fraud_count = int(part["TX_FRAUD"].sum())
        print(f"\n{name.upper()}")
        print(f"Rows:       {len(part):,}")
        print(f"Frauds:     {fraud_count:,}")
        print(f"Fraud rate: {part['TX_FRAUD'].mean() * 100:.3f}%")
        print(f"First:      {part['TX_DATETIME'].min()}")
        print(f"Last:       {part['TX_DATETIME'].max()}")

    print("\nSplit integrity checks: PASSED")
    print(f"Saved splits to: {OUTPUT_DIR}")
    print(f"Saved metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    main()
