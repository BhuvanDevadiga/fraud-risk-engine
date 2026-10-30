
import pandas as pd

from src.models.predict import FraudPredictor, FEATURE_COLUMNS

TEST_PATH = "data/processed/features_test.csv"


def main():
    test = pd.read_csv(TEST_PATH)

    predictor = FraudPredictor()

    # Use a real test row, excluding labels and identifiers.
    row = test.iloc[0]
    transaction = {
        column: row[column]
        for column in FEATURE_COLUMNS
    }

    result = predictor.predict_one(transaction)

    print("\nSAMPLE FRAUD PREDICTION")
    print("=" * 35)
    print(result)


if __name__ == "__main__":
    main()
