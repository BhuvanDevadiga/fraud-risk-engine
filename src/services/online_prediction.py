
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.db.models import Transaction
class OnlineFraudService:

    def __init__(self, predictor):
        self.predictor = predictor

    def predict(self, transaction: dict, db: Session):
        transaction_id = transaction["TRANSACTION_ID"]
        timestamp = transaction["TX_DATETIME"]
        customer_id = transaction["CUSTOMER_ID"]
        terminal_id = transaction["TERMINAL_ID"]
        amount = transaction["TX_AMOUNT"]

        try:
            with db.begin():

                lock_keys = sorted([
                    f"customer:{customer_id}",
                    f"terminal:{terminal_id}",
                ])

                if db.bind.dialect.name == "postgresql":
                    for key in lock_keys:
                        db.execute(
                        text(
                            "SELECT pg_advisory_xact_lock("
                            "hashtextextended(:lock_key, 0))"
                        ),
                        {"lock_key": key},
                    )

                # Check duplicate transaction ID.
                existing = db.get(Transaction, transaction_id)

                if existing:
                    raise ValueError("Transaction ID already exists.")

                # Customer history.
                customer_query = select(
                    func.count(Transaction.transaction_id),
                    func.coalesce(func.avg(Transaction.tx_amount), 0),
                    func.max(Transaction.tx_datetime),
                ).where(
                    Transaction.customer_id == customer_id,
                    Transaction.tx_datetime < timestamp,
                )

                # Terminal history.
                terminal_query = select(
                    func.count(Transaction.transaction_id),
                    func.coalesce(func.avg(Transaction.tx_amount), 0),
                    func.max(Transaction.tx_datetime),
                ).where(
                    Transaction.terminal_id == terminal_id,
                    Transaction.tx_datetime < timestamp,
                )

                customer_count, customer_mean, customer_last = (
                    db.execute(customer_query).one()
                )

                terminal_count, terminal_mean, terminal_last = (
                    db.execute(terminal_query).one()
                )
                if customer_last and customer_last.tzinfo is None:
                    customer_last = customer_last.replace(tzinfo=timestamp.tzinfo)

                if terminal_last and terminal_last.tzinfo is None:
                    terminal_last = terminal_last.replace(tzinfo=timestamp.tzinfo)

                day_of_week = timestamp.weekday()

                features = {
                    "TX_AMOUNT": float(amount),
                    "TX_HOUR": timestamp.hour,
                    "TX_DAY_OF_WEEK": day_of_week,
                    "TX_IS_WEEKEND": int(day_of_week >= 5),

                    "CUSTOMER_PREV_TX_COUNT": customer_count,
                    "CUSTOMER_PREV_AMOUNT_MEAN": float(customer_mean),
                    "CUSTOMER_SECONDS_SINCE_PREV_TX": (
                        (timestamp - customer_last).total_seconds()
                        if customer_last else -1.0
                    ),

                    "TERMINAL_PREV_TX_COUNT": terminal_count,
                    "TERMINAL_PREV_AMOUNT_MEAN": float(terminal_mean),
                    "TERMINAL_SECONDS_SINCE_PREV_TX": (
                        (timestamp - terminal_last).total_seconds()
                        if terminal_last else -1.0
                    ),
                }

                result = self.predictor.predict_one(features)

                db.add(
                    Transaction(
                        transaction_id=transaction_id,
                        customer_id=customer_id,
                        terminal_id=terminal_id,
                        tx_amount=amount,
                        tx_datetime=timestamp,
                    )
                )

                db.flush()

            return result

        except IntegrityError as exc:
            db.rollback()
            raise ValueError(
                "Transaction ID already exists."
            ) from exc