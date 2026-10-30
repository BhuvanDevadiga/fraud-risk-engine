

import pandas as pd

RAW_PATH = "data/raw/transactions.csv"

df = pd.read_csv(
    RAW_PATH,
    usecols=[
        "TRANSACTION_ID",
        "TX_DATETIME",
        "TERMINAL_ID",
        "TX_AMOUNT",
        "TX_FRAUD",
        "TX_FRAUD_SCENARIO",
    ],
    parse_dates=["TX_DATETIME"],
)

df = df.sort_values(
    ["TERMINAL_ID", "TX_DATETIME", "TRANSACTION_ID"]
).reset_index(drop=True)

# Count prior transactions for each terminal in the previous 24 hours.
# The current transaction is excluded.
df["TERMINAL_PREV_1D_TX_COUNT"] = 0

for _, group in df.groupby("TERMINAL_ID", sort=False):
    times = group["TX_DATETIME"]
    counts = []

    for timestamp in times:
        start = timestamp - pd.Timedelta(days=1)
        prior_count = (
            (times >= start) & (times < timestamp)
        ).sum()
        counts.append(prior_count)

    df.loc[group.index, "TERMINAL_PREV_1D_TX_COUNT"] = counts

# Recompute all-time terminal history using only earlier transactions.
df["TERMINAL_PREV_TX_COUNT"] = (
    df.groupby("TERMINAL_ID").cumcount()
)

df["TERMINAL_PREV_AMOUNT_MEAN"] = (
    df.groupby("TERMINAL_ID")["TX_AMOUNT"]
    .transform(lambda s: s.expanding().mean().shift(1))
)

validation_start = pd.Timestamp("2018-04-21")
validation_end = pd.Timestamp("2018-04-26")

validation = df[
    (df["TX_DATETIME"] >= validation_start)
    & (df["TX_DATETIME"] < validation_end)
].copy()

scenario_2 = validation[
    (validation["TX_FRAUD"] == 1)
    & (validation["TX_FRAUD_SCENARIO"] == 2)
]

legitimate = validation[validation["TX_FRAUD"] == 0]

print("\nPRIOR TERMINAL ACTIVITY — VALIDATION PERIOD")
print("=" * 65)
print(f"Scenario 2 fraud transactions: {len(scenario_2)}")
print(f"Legitimate transactions: {len(legitimate)}")

columns = [
    "TERMINAL_PREV_1D_TX_COUNT",
    "TERMINAL_PREV_TX_COUNT",
    "TERMINAL_PREV_AMOUNT_MEAN",
]

for column in columns:
    print(f"\n{column}")
    print(
        pd.DataFrame({
            "Scenario 2 fraud": scenario_2[column].describe(),
            "Legitimate": legitimate[column].describe(),
        }).round(2)
    )
