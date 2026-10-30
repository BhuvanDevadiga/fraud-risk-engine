
import pandas as pd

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


VALIDATION_PATH = "data/processed/features_validation.csv"
RAW_PATH = "data/raw/transactions.csv"
MODEL_PATH = "models/best_validation_candidate.joblib"


validation = pd.read_csv(VALIDATION_PATH)
print("Validation columns:", validation.columns.tolist())

missing = [col for col in FEATURE_COLUMNS if col not in validation.columns]
if missing:
    raise ValueError(f"Expected model features missing from validation CSV: {missing}")

raw = pd.read_csv(
    RAW_PATH,
    usecols=[
        "TRANSACTION_ID",
        "TX_FRAUD",
        "TX_FRAUD_SCENARIO",
    ],
)

# Reuse the same model selected during validation comparison.
import joblib

model = joblib.load(MODEL_PATH)

X = validation[FEATURE_COLUMNS]
scores = model.predict_proba(X)[:, 1]

analysis = validation.copy()
analysis["FRAUD_SCORE"] = scores

analysis = analysis.merge(
    raw,
    on=["TRANSACTION_ID", "TX_FRAUD"],
    how="left",
    validate="one_to_one",
    suffixes=("", "_RAW"),
)

if analysis["TX_FRAUD_SCENARIO"].isna().any():
    raise ValueError("Some validation transactions have no matching scenario label.")

# Focus on Scenario 2 frauds and legitimate transactions.
scenario_2 = analysis[
    (analysis["TX_FRAUD"] == 1)
    & (analysis["TX_FRAUD_SCENARIO"] == 2)
].copy()

legitimate = analysis[analysis["TX_FRAUD"] == 0].copy()

print("\nSCENARIO 2 DIAGNOSTICS")
print("=" * 75)
print(f"Scenario 2 fraud cases: {len(scenario_2)}")
print(f"Legitimate validation transactions: {len(legitimate)}")
print(f"Scenario 2 fraud median score: {scenario_2['FRAUD_SCORE'].median():.4f}")
print(f"Legitimate median score: {legitimate['FRAUD_SCORE'].median():.4f}")
print(f"Scenario 2 fraud score 90th percentile: {scenario_2['FRAUD_SCORE'].quantile(0.90):.4f}")
print(f"Legitimate score 90th percentile: {legitimate['FRAUD_SCORE'].quantile(0.90):.4f}")

# Compare feature distributions without using labels as model inputs.
comparison = pd.DataFrame({
    "scenario_2_fraud_median": scenario_2[FEATURE_COLUMNS].median(),
    "legitimate_median": legitimate[FEATURE_COLUMNS].median(),
    "scenario_2_fraud_mean": scenario_2[FEATURE_COLUMNS].mean(),
    "legitimate_mean": legitimate[FEATURE_COLUMNS].mean(),
})

print("\nFEATURE DISTRIBUTION COMPARISON")
print("=" * 75)
print(comparison.round(3).to_string())

# Check how many Scenario 2 frauds would be caught at several thresholds.
print("\nSCENARIO 2 RECALL BY THRESHOLD")
print("=" * 75)

for threshold in [0.10, 0.20, 0.30, 0.40, 0.50]:
    detected = (scenario_2["FRAUD_SCORE"] >= threshold).sum()
    recall = detected / len(scenario_2) if len(scenario_2) else 0.0
    print(
        f"Threshold {threshold:.2f} | "
        f"Detected {detected:3d}/{len(scenario_2)} | "
        f"Recall {recall:.2%}"
    )
