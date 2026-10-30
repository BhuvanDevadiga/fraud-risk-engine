import pandas as pd

RAW_PATH = "data/raw/transactions.csv"

df = pd.read_csv(
    RAW_PATH,
    usecols=[
        "TX_DATETIME",
        "TERMINAL_ID",
        "TX_FRAUD",
        "TX_FRAUD_SCENARIO",
    ],
    parse_dates=["TX_DATETIME"],
)

start = pd.Timestamp("2018-04-21")
end = pd.Timestamp("2018-04-26")

validation = df[
    (df["TX_DATETIME"] >= start)
    & (df["TX_DATETIME"] < end)
].copy()

scenario2 = validation[
    (validation["TX_FRAUD"] == 1)
    & (validation["TX_FRAUD_SCENARIO"] == 2)
]

top_terminals = (
    scenario2["TERMINAL_ID"]
    .value_counts()
    .head(15)
    .index
)

validation["IS_SCENARIO2"] = (
    (validation["TX_FRAUD"] == 1)
    & (validation["TX_FRAUD_SCENARIO"] == 2)
).astype(int)

summary = (
    validation[validation["TERMINAL_ID"].isin(top_terminals)]
    .groupby("TERMINAL_ID")
    .agg(
        transactions=("TX_FRAUD", "size"),
        frauds=("TX_FRAUD", "sum"),
        scenario2_frauds=("IS_SCENARIO2", "sum"),
        first_seen=("TX_DATETIME", "min"),
        last_seen=("TX_DATETIME", "max"),
    )
)

summary["fraud_rate"] = (
    summary["frauds"] / summary["transactions"]
).round(3)

summary = summary.sort_values(
    "scenario2_frauds", ascending=False
)

print("\nTOP SCENARIO 2 TERMINALS — VALIDATION")
print("=" * 75)
print(summary.to_string())