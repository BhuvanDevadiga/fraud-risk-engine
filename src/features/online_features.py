
from collections import defaultdict
from datetime import datetime

import pandas as pd


class OnlineFeatureBuilder:
    """Build transaction features from previously observed history."""

    def __init__(self):
        self.customer_history = defaultdict(
            lambda: {"count": 0, "amount_sum": 0.0, "last_time": None}
        )
        self.terminal_history = defaultdict(
            lambda: {"count": 0, "amount_sum": 0.0, "last_time": None}
        )
        self.last_transaction_time = None

    @staticmethod
    def _parse_time(value):
        timestamp = pd.Timestamp(value)

        if pd.isna(timestamp):
            raise ValueError("TX_DATETIME must be a valid timestamp")

        return timestamp

    @staticmethod
    def _history_features(history, entity_id, timestamp, prefix):
        state = history[entity_id]
        count = state["count"]
        last_time = state["last_time"]

        mean_amount = (
            state["amount_sum"] / count if count else 0.0
        )

        seconds_since_previous = (
            (timestamp - last_time).total_seconds()
            if last_time is not None
            else -1.0
        )

        return {
            f"{prefix}_PREV_TX_COUNT": count,
            f"{prefix}_PREV_AMOUNT_MEAN": mean_amount,
            f"{prefix}_SECONDS_SINCE_PREV_TX": seconds_since_previous,
        }

    def build_features(self, transaction):
        """Calculate features without changing stored history."""
        required = {
            "CUSTOMER_ID",
            "TERMINAL_ID",
            "TX_AMOUNT",
            "TX_DATETIME",
        }
        missing = required - transaction.keys()

        if missing:
            raise ValueError(
                f"Missing transaction fields: {sorted(missing)}"
            )

        timestamp = self._parse_time(transaction["TX_DATETIME"])
        amount = float(transaction["TX_AMOUNT"])

        if not amount > 0:
            raise ValueError("TX_AMOUNT must be greater than zero")

        if self.last_transaction_time is not None:
            if timestamp < self.last_transaction_time:
                raise ValueError(
                    "Out-of-order transactions are not supported"
                )

        hour = timestamp.hour
        day_of_week = timestamp.dayofweek

        features = {
            "TX_AMOUNT": amount,
            "TX_HOUR": hour,
            "TX_DAY_OF_WEEK": day_of_week,
            "TX_IS_WEEKEND": int(day_of_week >= 5),
        }

        features.update(
            self._history_features(
                self.customer_history,
                transaction["CUSTOMER_ID"],
                timestamp,
                "CUSTOMER",
            )
        )
        features.update(
            self._history_features(
                self.terminal_history,
                transaction["TERMINAL_ID"],
                timestamp,
                "TERMINAL",
            )
        )

        return features

    def update_history(self, transaction):
        """Record a transaction only after its features are calculated."""
        timestamp = self._parse_time(transaction["TX_DATETIME"])
        amount = float(transaction["TX_AMOUNT"])

        if self.last_transaction_time is not None:
            if timestamp < self.last_transaction_time:
                raise ValueError(
                    "Out-of-order transactions are not supported"
                )

        for history, entity_id in (
            (self.customer_history, transaction["CUSTOMER_ID"]),
            (self.terminal_history, transaction["TERMINAL_ID"]),
        ):
            state = history[entity_id]
            state["count"] += 1
            state["amount_sum"] += amount
            state["last_time"] = timestamp

        self.last_transaction_time = timestamp

    def process_transaction(self, transaction):
        """Calculate features, then update history."""
        features = self.build_features(transaction)
        self.update_history(transaction)
        return features
