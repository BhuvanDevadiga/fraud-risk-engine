
from pathlib import Path
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_metadata.json"

TRANSACTIONS_PATH = RAW_DATA_DIR / "transactions.csv"
CUSTOMERS_PATH = RAW_DATA_DIR / "customer_profiles.csv"
TERMINALS_PATH = RAW_DATA_DIR / "terminal_profiles.csv"


def main():
    print("=" * 70)
    print("FRAUD RISK ENGINE - DATA QUALITY PROFILE")
    print("=" * 70)

    # Load generated data
    transactions = pd.read_csv(
        TRANSACTIONS_PATH,
        parse_dates=["TX_DATETIME"],
    )
    customers = pd.read_csv(CUSTOMERS_PATH)
    terminals = pd.read_csv(TERMINALS_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    print("\n1. DATASET SIZE")
    print(f"Transactions: {len(transactions):,}")
    print(f"Customers:    {len(customers):,}")
    print(f"Terminals:    {len(terminals):,}")

    print("\n2. TRANSACTION SCHEMA")
    print(transactions.dtypes.to_string())

    print("\n3. MISSING VALUES")
    missing = transactions.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "None")

    print("\n4. DUPLICATE CHECKS")
    print(
        "Duplicate full rows:",
        transactions.duplicated().sum(),
    )
    print(
        "Duplicate transaction IDs:",
        transactions["TRANSACTION_ID"].duplicated().sum(),
    )
    print(
        "Duplicate customer-terminal-time combinations:",
        transactions.duplicated(
            subset=["TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID"]
        ).sum(),
    )

    print("\n5. TIMESTAMP RANGE")
    print("First transaction:", transactions["TX_DATETIME"].min())
    print("Last transaction: ", transactions["TX_DATETIME"].max())
    print("Distinct transaction dates:", transactions["TX_DATETIME"].dt.date.nunique())

    print("\n6. FRAUD SUMMARY")
    print("Fraud labels:")
    print(transactions["TX_FRAUD"].value_counts(dropna=False).sort_index())
    print(f"Fraud rate: {transactions['TX_FRAUD'].mean() * 100:.3f}%")

    print("\n7. FRAUD SCENARIOS")
    print(
        transactions.groupby("TX_FRAUD_SCENARIO")
        .agg(
            rows=("TRANSACTION_ID", "size"),
            fraud_rows=("TX_FRAUD", "sum"),
            mean_amount=("TX_AMOUNT", "mean"),
        )
        .round(3)
        .to_string()
    )

    print("\n8. DAILY TRANSACTION AND FRAUD COUNTS")
    daily = (
        transactions.assign(
            TX_DATE=transactions["TX_DATETIME"].dt.date
        )
        .groupby("TX_DATE")
        .agg(
            transactions=("TRANSACTION_ID", "size"),
            frauds=("TX_FRAUD", "sum"),
            mean_amount=("TX_AMOUNT", "mean"),
        )
    )
    daily["fraud_rate_pct"] = (
        daily["frauds"] / daily["transactions"] * 100
    )
    print(daily.round(3).to_string())

    print("\n9. TRANSACTION AMOUNTS")
    print(
        transactions["TX_AMOUNT"]
        .describe(percentiles=[0.5, 0.9, 0.95, 0.99])
        .round(3)
        .to_string()
    )
    print("Non-positive amounts:", (transactions["TX_AMOUNT"] <= 0).sum())

    print("\n10. ENTITY COVERAGE")
    print(
        "Customers with transactions:",
        transactions["CUSTOMER_ID"].nunique(),
    )
    print(
        "Terminals with transactions:",
        transactions["TERMINAL_ID"].nunique(),
    )
    print(
        "Customer IDs missing from profiles:",
        (~transactions["CUSTOMER_ID"].isin(customers["CUSTOMER_ID"])).sum(),
    )
    print(
        "Terminal IDs missing from profiles:",
        (~transactions["TERMINAL_ID"].isin(terminals["TERMINAL_ID"])).sum(),
    )

    print("\n11. MOST ACTIVE CUSTOMERS")
    print(
        transactions.groupby("CUSTOMER_ID")
        .size()
        .nlargest(10)
        .to_string()
    )

    print("\n12. MOST ACTIVE TERMINALS")
    print(
        transactions.groupby("TERMINAL_ID")
        .size()
        .nlargest(10)
        .to_string()
    )

    print("\n13. GENERATION METADATA")
    print(json.dumps(metadata, indent=2))

    # Basic hard checks: fail rather than silently accept invalid data.
    errors = []

    if transactions.empty:
        errors.append("Transactions dataset is empty.")

    if transactions["TRANSACTION_ID"].isna().any():
        errors.append("Missing transaction IDs.")

    if transactions["TRANSACTION_ID"].duplicated().any():
        errors.append("Duplicate transaction IDs.")

    if transactions["TX_FRAUD"].isna().any():
        errors.append("Missing fraud labels.")

    if not transactions["TX_FRAUD"].isin([0, 1]).all():
        errors.append("Fraud labels must be 0 or 1.")

    if transactions["TX_DATETIME"].isna().any():
        errors.append("Invalid or missing transaction timestamps.")

    if (transactions["TX_AMOUNT"] <= 0).any():
        errors.append("Non-positive transaction amounts detected.")

    print("\n" + "=" * 70)
    if errors:
        print("DATA QUALITY CHECKS: FAILED")
        for error in errors:
            print("-", error)
        raise SystemExit(1)

    print("BASIC DATA QUALITY CHECKS: PASSED")
    print("Review the report above before proceeding.")


if __name__ == "__main__":
    main()