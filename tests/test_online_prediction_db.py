from datetime import datetime, timezone
from uuid import uuid4

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.db.database import Base
from src.db.models import Transaction
from src.services.online_prediction import OnlineFraudService


class DummyPredictor:
    def predict_one(self, features):
        self.features = features
        return {
            "fraud_probability": 0.25,
            "is_flagged": False,
        }


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    TestingSession = sessionmaker(bind=engine)

    with TestingSession() as session:
        yield session

    engine.dispose()


def test_online_prediction_saves_transaction(db_session):
    predictor = DummyPredictor()
    service = OnlineFraudService(predictor)

    transaction = {
        "TRANSACTION_ID": uuid4(),
        "CUSTOMER_ID": 1001,
        "TERMINAL_ID": 2001,
        "TX_AMOUNT": 250.50,
        "TX_DATETIME": datetime(2026, 11, 2, 10, 30, tzinfo=timezone.utc),
    }

    result = service.predict(transaction, db_session)

    assert result["is_flagged"] is False

    saved = db_session.get(
        Transaction,
        transaction["TRANSACTION_ID"],
    )

    assert saved is not None
    assert saved.customer_id == 1001


def test_duplicate_transaction_is_rejected(db_session):
    predictor = DummyPredictor()
    service = OnlineFraudService(predictor)

    transaction = {
        "TRANSACTION_ID": uuid4(),
        "CUSTOMER_ID": 1001,
        "TERMINAL_ID": 2001,
        "TX_AMOUNT": 250.50,
        "TX_DATETIME": datetime(2026, 11, 2, 10, 30, tzinfo=timezone.utc),
    }

    service.predict(transaction, db_session)

    with pytest.raises(ValueError, match="already exists"):
        service.predict(transaction, db_session)


def test_historical_features_are_calculated(db_session):
    predictor = DummyPredictor()
    service = OnlineFraudService(predictor)

    first_time = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)

    db_session.add(
        Transaction(
            transaction_id=uuid4(),
            customer_id=1001,
            terminal_id=2001,
            tx_amount=100,
            tx_datetime=first_time,
        )
    )
    db_session.commit()

    transaction = {
        "TRANSACTION_ID": uuid4(),
        "CUSTOMER_ID": 1001,
        "TERMINAL_ID": 2001,
        "TX_AMOUNT": 250.50,
        "TX_DATETIME": datetime(2026, 11, 2, 11, 0, tzinfo=timezone.utc),
    }

    service.predict(transaction, db_session)

    features = predictor.features

    assert features["CUSTOMER_PREV_TX_COUNT"] == 1
    assert features["CUSTOMER_PREV_AMOUNT_MEAN"] == 100.0
    assert features["CUSTOMER_SECONDS_SINCE_PREV_TX"] == 3600.0

    assert features["TERMINAL_PREV_TX_COUNT"] == 1
    assert features["TERMINAL_PREV_AMOUNT_MEAN"] == 100.0
    assert features["TERMINAL_SECONDS_SINCE_PREV_TX"] == 3600.0

def test_same_timestamp_transactions_do_not_affect_each_other(db_session):
    predictor = DummyPredictor()
    service = OnlineFraudService(predictor)

    timestamp = datetime(
        2026, 11, 2, 12, 0, tzinfo=timezone.utc
    )

    first = {
        "TRANSACTION_ID": uuid4(),
        "CUSTOMER_ID": 1001,
        "TERMINAL_ID": 2001,
        "TX_AMOUNT": 100,
        "TX_DATETIME": timestamp,
    }

    second = {
        "TRANSACTION_ID": uuid4(),
        "CUSTOMER_ID": 1001,
        "TERMINAL_ID": 2001,
        "TX_AMOUNT": 200,
        "TX_DATETIME": timestamp,
    }

    service.predict(first, db_session)
    service.predict(second, db_session)

    assert predictor.features["CUSTOMER_PREV_TX_COUNT"] == 0
    assert predictor.features["TERMINAL_PREV_TX_COUNT"] == 0