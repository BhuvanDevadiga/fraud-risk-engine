
import pandas as pd
import pytest

from src.features.online_features import OnlineFeatureBuilder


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


def test_online_features_match_offline_sample():
    raw = pd.read_csv("data/raw/transactions.csv")
    offline = pd.read_csv("data/processed/features_train.csv")

    raw["TX_DATETIME"] = pd.to_datetime(raw["TX_DATETIME"])
    offline["TX_DATETIME"] = pd.to_datetime(offline["TX_DATETIME"])

    raw = raw.sort_values(
        ["TX_DATETIME", "TRANSACTION_ID"]
    ).reset_index(drop=True)

    offline = offline.set_index("TRANSACTION_ID")

    builder = OnlineFeatureBuilder()

    # Keep this first parity test small and deterministic.
    sample = raw[
    raw["TRANSACTION_ID"].isin(offline.index)
    ].copy()

    for timestamp, group in sample.groupby(
        "TX_DATETIME", sort=True
    ):
        pending_updates = []

        for _, transaction in group.iterrows():
            transaction_dict = transaction.to_dict()
            features = builder.build_features(transaction_dict)

            expected = offline.loc[
                transaction["TRANSACTION_ID"], FEATURE_COLUMNS
            ]

            actual = pd.Series(features)

            for column in FEATURE_COLUMNS:
                assert actual[column] == pytest.approx(
                    expected[column], abs=1e-8
                ), (
                    f"Mismatch in {column} for transaction "
                    f"{transaction['TRANSACTION_ID']}"
                )

            pending_updates.append(transaction_dict)

        
        for transaction_dict in pending_updates:
            builder.update_history(transaction_dict)
