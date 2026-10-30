
import pandas as pd

from src.features.build_features import (
    FEATURE_COLUMNS,
    add_entity_history,
)


def make_transactions(rows):
    """Build a small transaction dataset for deterministic tests."""
    return pd.DataFrame(
        rows,
        columns=[
            "TRANSACTION_ID",
            "TX_DATETIME",
            "CUSTOMER_ID",
            "TERMINAL_ID",
            "TX_AMOUNT",
            "TX_FRAUD",
        ],
    ).assign(
        TX_DATETIME=lambda df: pd.to_datetime(df["TX_DATETIME"])
    )


def test_first_transaction_has_no_history():
    df = make_transactions([
        (1, "2018-04-01 10:00:00", 100, 10, 50.0, 0),
    ])

    result = add_entity_history(df, "CUSTOMER_ID", "CUSTOMER")

    row = result.iloc[0]
    assert row["CUSTOMER_PREV_TX_COUNT"] == 0
    assert row["CUSTOMER_PREV_AMOUNT_MEAN"] == 0.0
    assert row["CUSTOMER_SECONDS_SINCE_PREV_TX"] == -1.0


def test_history_uses_only_earlier_transactions():
    df = make_transactions([
        (1, "2018-04-01 10:00:00", 100, 10, 50.0, 0),
        (2, "2018-04-01 10:01:00", 100, 11, 70.0, 1),
        (3, "2018-04-01 10:03:00", 100, 12, 90.0, 0),
    ])

    result = add_entity_history(df, "CUSTOMER_ID", "CUSTOMER")
    result = result.sort_values("TRANSACTION_ID").reset_index(drop=True)

    second = result.iloc[1]
    assert second["CUSTOMER_PREV_TX_COUNT"] == 1
    assert second["CUSTOMER_PREV_AMOUNT_MEAN"] == 50.0
    assert second["CUSTOMER_SECONDS_SINCE_PREV_TX"] == 60.0

    third = result.iloc[2]
    assert third["CUSTOMER_PREV_TX_COUNT"] == 2
    assert third["CUSTOMER_PREV_AMOUNT_MEAN"] == 60.0
    assert third["CUSTOMER_SECONDS_SINCE_PREV_TX"] == 120.0


def test_same_timestamp_transactions_do_not_influence_each_other():
    df = make_transactions([
        (1, "2018-04-01 10:00:00", 100, 10, 20.0, 0),
        (2, "2018-04-01 10:00:00", 100, 11, 80.0, 1),
        (3, "2018-04-01 10:01:00", 100, 12, 40.0, 0),
    ])

    result = add_entity_history(df, "CUSTOMER_ID", "CUSTOMER")
    result = result.sort_values("TRANSACTION_ID").reset_index(drop=True)

    # Both simultaneous transactions have no earlier history.
    for index in [0, 1]:
        assert result.loc[index, "CUSTOMER_PREV_TX_COUNT"] == 0
        assert result.loc[index, "CUSTOMER_PREV_AMOUNT_MEAN"] == 0.0

    # The later transaction sees both earlier transactions.
    later = result.iloc[2]
    assert later["CUSTOMER_PREV_TX_COUNT"] == 2
    assert later["CUSTOMER_PREV_AMOUNT_MEAN"] == 50.0


def test_adding_future_transactions_does_not_change_past_features():
    original = make_transactions([
        (1, "2018-04-01 10:00:00", 100, 10, 50.0, 0),
        (2, "2018-04-01 10:01:00", 100, 11, 70.0, 0),
    ])

    extended = make_transactions([
        (1, "2018-04-01 10:00:00", 100, 10, 50.0, 0),
        (2, "2018-04-01 10:01:00", 100, 11, 70.0, 0),
        (3, "2018-04-01 10:05:00", 100, 12, 999.0, 1),
    ])

    original_features = add_entity_history(
        original, "CUSTOMER_ID", "CUSTOMER"
    )
    extended_features = add_entity_history(
        extended, "CUSTOMER_ID", "CUSTOMER"
    )

    columns = [
        "CUSTOMER_PREV_TX_COUNT",
        "CUSTOMER_PREV_AMOUNT_MEAN",
        "CUSTOMER_SECONDS_SINCE_PREV_TX",
    ]

    pd.testing.assert_frame_equal(
        original_features[columns].reset_index(drop=True),
        extended_features.loc[
            extended_features["TRANSACTION_ID"].isin([1, 2]), columns
        ].reset_index(drop=True),
    )


def test_model_features_exclude_labels_and_identifiers():
    forbidden = {
        "TRANSACTION_ID",
        "TX_DATETIME",
        "CUSTOMER_ID",
        "TERMINAL_ID",
        "TX_FRAUD",
        "TX_FRAUD_SCENARIO",
    }

    assert forbidden.isdisjoint(FEATURE_COLUMNS)


def test_terminal_history_uses_only_earlier_transactions():
    df = make_transactions([
        (1, "2018-04-01 10:00:00", 100, 10, 40.0, 0),
        (2, "2018-04-01 10:02:00", 101, 10, 60.0, 1),
        (3, "2018-04-01 10:05:00", 102, 10, 80.0, 0),
    ])

    result = add_entity_history(df, "TERMINAL_ID", "TERMINAL")
    result = result.sort_values("TRANSACTION_ID").reset_index(drop=True)

    assert result.loc[0, "TERMINAL_PREV_TX_COUNT"] == 0
    assert result.loc[1, "TERMINAL_PREV_TX_COUNT"] == 1
    assert result.loc[1, "TERMINAL_PREV_AMOUNT_MEAN"] == 40.0
    assert result.loc[2, "TERMINAL_PREV_TX_COUNT"] == 2
    assert result.loc[2, "TERMINAL_PREV_AMOUNT_MEAN"] == 50.0


def test_saved_feature_splits_preserve_rows_and_labels():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"

    expected = {
        "train": (76463, 722),
        "validation": (19250, 345),
        "test": (19297, 386),
    }

    for name, (expected_rows, expected_frauds) in expected.items():
        path = processed_dir / f"features_{name}.csv"
        assert path.exists(), f"Missing feature file: {path.name}"

        data = pd.read_csv(path)

        assert len(data) == expected_rows
        assert int(data["TX_FRAUD"].sum()) == expected_frauds
        assert "TX_FRAUD_SCENARIO" not in data.columns
        assert not data["TRANSACTION_ID"].duplicated().any()
