
from pathlib import Path
import json

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "data" / "raw" / "transactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_END = pd.Timestamp("2018-04-21")
VALIDATION_END = pd.Timestamp("2018-04-26")

REQUIRED_COLUMNS = {
    "TRANSACTION_ID",
    "TX_DATETIME",
    "CUSTOMER_ID",
    "TERMINAL_ID",
    "TX_AMOUNT",
    "TX_FRAUD",
}

# These are the only columns intended as model inputs in this first version.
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


def add_entity_history(
    df: pd.DataFrame,
    entity_column: str,
    prefix: str,
) -> pd.DataFrame:
    """Add history features using strictly earlier timestamps only."""

    # Aggregate transactions sharing an entity and exact timestamp.
    # This prevents simultaneous transactions from influencing each other.
    history = (
        df.groupby([entity_column, "TX_DATETIME"], sort=True)
        .agg(
            CURRENT_TX_COUNT=("TRANSACTION_ID", "size"),
            CURRENT_AMOUNT_SUM=("TX_AMOUNT", "sum"),
        )
        .reset_index()
    )

    grouped = history.groupby(entity_column, sort=False)

    # Cumulative totals minus the current timestamp's entire group
    # give totals from strictly earlier timestamps.
    history["PREV_TX_COUNT"] = (
        grouped["CURRENT_TX_COUNT"].cumsum()
        - history["CURRENT_TX_COUNT"]
    )

    history["PREV_AMOUNT_SUM"] = (
        grouped["CURRENT_AMOUNT_SUM"].cumsum()
        - history["CURRENT_AMOUNT_SUM"]
    )

    history["PREV_AMOUNT_MEAN"] = (
        history["PREV_AMOUNT_SUM"]
        / history["PREV_TX_COUNT"].replace(0, float("nan"))
    ).fillna(0.0)

    history["PREV_TIMESTAMP"] = grouped["TX_DATETIME"].shift(1)

    history["SECONDS_SINCE_PREV_TX"] = (
        history["TX_DATETIME"] - history["PREV_TIMESTAMP"]
    ).dt.total_seconds().fillna(-1.0)

    history = history.rename(
        columns={
            "PREV_TX_COUNT": f"{prefix}_PREV_TX_COUNT",
            "PREV_AMOUNT_MEAN": f"{prefix}_PREV_AMOUNT_MEAN",
            "SECONDS_SINCE_PREV_TX": f"{prefix}_SECONDS_SINCE_PREV_TX",
        }
    )

    return df.merge(
        history[
            [
                entity_column,
                "TX_DATETIME",
                f"{prefix}_PREV_TX_COUNT",
                f"{prefix}_PREV_AMOUNT_MEAN",
                f"{prefix}_SECONDS_SINCE_PREV_TX",
            ]
        ],
        on=[entity_column, "TX_DATETIME"],
        how="left",
        validate="many_to_one",
    )


def main():
    df = pd.read_csv(SOURCE_PATH, parse_dates=["TX_DATETIME"])

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("The source dataset is empty.")

    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Missing values found in required source columns.")

    if df["TRANSACTION_ID"].duplicated().any():
        raise ValueError("TRANSACTION_ID must be unique.")

    if not df["TX_FRAUD"].isin([0, 1]).all():
        raise ValueError("TX_FRAUD must contain only 0 and 1.")

    if (df["TX_AMOUNT"] <= 0).any():
        raise ValueError("TX_AMOUNT must be positive.")

    # Stable ordering makes output reproducible.
    df = df.sort_values(
        ["TX_DATETIME", "TRANSACTION_ID"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Transaction time features.
    df["TX_HOUR"] = df["TX_DATETIME"].dt.hour
    df["TX_DAY_OF_WEEK"] = df["TX_DATETIME"].dt.dayofweek
    df["TX_IS_WEEKEND"] = (
        df["TX_DAY_OF_WEEK"] >= 5
    ).astype("int8")

    # History uses all earlier transactions, including earlier
    # periods when processing validation and test.
    # It never uses fraud labels to calculate history.
    df = add_entity_history(
        df, "CUSTOMER_ID", "CUSTOMER"
    )

    df = add_entity_history(
        df, "TERMINAL_ID", "TERMINAL"
    )

    # Ensure all intended model features are present and finite.
    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Missing values found in model features.")

    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
    
        raise ValueError("Non-finite values found in model features.")

    # Explicitly select columns: simulator scenario is not exported.
    output_columns = [
        "TRANSACTION_ID",
        "TX_DATETIME",
        "CUSTOMER_ID",
        "TERMINAL_ID",
        *FEATURE_COLUMNS,
        "TX_FRAUD",
    ]

    dates = df["TX_DATETIME"].dt.normalize()

    splits = {
        "train": df.loc[dates < TRAIN_END],
        "validation": df.loc[
            (dates >= TRAIN_END) & (dates < VALIDATION_END)
        ],
        "test": df.loc[dates >= VALIDATION_END],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "feature_version": "1.0.0",
        "source": "data/raw/transactions.csv",
        "history_policy": (
            "Uses transactions with strictly earlier timestamps; "
            "same-timestamp transactions are excluded from one another's history."
        ),
        "label": "TX_FRAUD",
        "excluded_from_model_inputs": [
            "TRANSACTION_ID",
            "TX_DATETIME",
            "CUSTOMER_ID",
            "TERMINAL_ID",
            "TX_FRAUD_SCENARIO",
        ],
        "feature_columns": FEATURE_COLUMNS,
        "splits": {},
    }

    for name, part in splits.items():
        if part.empty:
            raise ValueError(f"The {name} split is empty.")

        output_path = OUTPUT_DIR / f"features_{name}.csv"
        part[output_columns].to_csv(output_path, index=False)

        metadata["splits"][name] = {
            "file": output_path.name,
            "rows": int(len(part)),
            "frauds": int(part["TX_FRAUD"].sum()),
            "fraud_rate": float(part["TX_FRAUD"].mean()),
        }

    (OUTPUT_DIR / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("FEATURE ENGINEERING COMPLETED")
    print(f"Model inputs: {len(FEATURE_COLUMNS)}")
    print(f"Output directory: {OUTPUT_DIR}")

    for name, part in splits.items():
        print(
            f"{name.upper():10} "
            f"rows={len(part):,} "
            f"frauds={int(part['TX_FRAUD'].sum()):,} "
            f"rate={part['TX_FRAUD'].mean() * 100:.3f}%"
        )

    print("Historical feature checks: passed")
    print("Fraud scenario column excluded from output.")


if __name__ == "__main__":
    main()
