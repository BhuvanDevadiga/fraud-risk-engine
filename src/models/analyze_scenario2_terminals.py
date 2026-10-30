
import pandas as pd

RAW_PATH = "data/raw/transactions.csv"

df = pd.read_csv(
    RAW_PATH,
    usecols=[
        "TRANSACTION_ID",
        "TX_DATETIME",
        "TERMINAL_ID",
        "TX_FRAUD",
        "TX_FRAUD_SCENARIO",
    ],
    parse_dates=["TX_DATETIME"],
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

print("\nSCENARIO 2 TERMINAL CONCENTRATION")
print("=" * 65)

print(f"Scenario 2 fraud transactions: {len(scenario_2)}")
print(f"Distinct terminals in Scenario 2 frauds: {scenario_2['TERMINAL_ID'].nunique()}")
print(f"Distinct terminals in legitimate transactions: {legitimate['TERMINAL_ID'].nunique()}")

fraud_terminal_counts = scenario_2["TERMINAL_ID"].value_counts()
legitimate_terminal_counts = legitimate["TERMINAL_ID"].value_counts()

print("\nTop terminals by Scenario 2 fraud count:")
print(fraud_terminal_counts.head(15).to_string())

print("\nFraud transactions per terminal:")
print(fraud_terminal_counts.describe().round(2).to_string())

print("\nLegitimate transactions per terminal:")
print(legitimate_terminal_counts.describe().round(2).to_string())

fraud_terminals = set(scenario_2["TERMINAL_ID"])
legitimate_terminals = set(legitimate["TERMINAL_ID"])

print("\nTerminal overlap:")
print(
    "Terminals appearing in both groups:",
    len(fraud_terminals & legitimate_terminals),
)
print(
    "Scenario 2 terminals with legitimate transactions:",
    sum(
        terminal in legitimate_terminals
        for terminal in fraud_terminals
    ),
)
