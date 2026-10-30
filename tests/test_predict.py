
import pytest
import pandas as pd

from src.models.predict import FraudPredictor, FEATURE_COLUMNS


@pytest.fixture
def predictor():
    return FraudPredictor()


@pytest.fixture
def valid_transaction():
    test = pd.read_csv("data/processed/features_test.csv")
    row = test.iloc[0]

    return {
        column: row[column]
        for column in FEATURE_COLUMNS
    }


def test_prediction_returns_expected_fields(predictor, valid_transaction):
    result = predictor.predict_one(valid_transaction)

    assert set(result) == {
        "fraud_probability",
        "threshold",
        "is_flagged",
        "model",
        "version",
    }


def test_probability_is_in_valid_range(predictor, valid_transaction):
    result = predictor.predict_one(valid_transaction)

    assert 0.0 <= result["fraud_probability"] <= 1.0


def test_flag_matches_threshold(predictor, valid_transaction):
    result = predictor.predict_one(valid_transaction)

    assert result["is_flagged"] == (
        result["fraud_probability"] >= result["threshold"]
    )


def test_missing_feature_is_rejected(predictor, valid_transaction):
    valid_transaction.pop("TX_AMOUNT")

    with pytest.raises(ValueError, match="Missing required features"):
        predictor.predict_one(valid_transaction)


def test_non_numeric_feature_is_rejected(predictor, valid_transaction):
    valid_transaction["TX_AMOUNT"] = "invalid"

    with pytest.raises(ValueError, match="numeric"):
        predictor.predict_one(valid_transaction)


def test_missing_value_is_rejected(predictor, valid_transaction):
    valid_transaction["TX_AMOUNT"] = float("nan")

    with pytest.raises(ValueError, match="cannot be missing"):
        predictor.predict_one(valid_transaction)


def test_non_positive_amount_is_rejected(predictor, valid_transaction):
    valid_transaction["TX_AMOUNT"] = 0

    with pytest.raises(ValueError, match="greater than zero"):
        predictor.predict_one(valid_transaction)
