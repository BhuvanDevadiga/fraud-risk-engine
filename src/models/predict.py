
from pathlib import Path
import json
import joblib
import pandas as pd

MODELS_DIR = Path("models")
REGISTRY_PATH = MODELS_DIR / "model_registry.json"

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


class FraudPredictor:
    def __init__(self):
        if not REGISTRY_PATH.exists():
            raise FileNotFoundError(
                f"Model registry not found: {REGISTRY_PATH}"
            )

        with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
            registry = json.load(file)

        model_path = MODELS_DIR / registry["artifact"]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        self.model = joblib.load(model_path)
        self.threshold = float(registry["threshold"])
        self.model_name = registry["model_name"]
        self.version = registry["version"]

    def predict_one(self, transaction: dict) -> dict:
        missing = [
            column
            for column in FEATURE_COLUMNS
            if column not in transaction
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        features = pd.DataFrame(
            [{column: transaction[column] for column in FEATURE_COLUMNS}],
            columns=FEATURE_COLUMNS,
        )

        if features.isna().any().any():
            raise ValueError("Feature values cannot be missing.")

        try:
            features = features.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "All feature values must be numeric."
            ) from exc

        if not all(
            features[column].map(lambda value: value != float("inf")
                                  and value != float("-inf")).all()
            for column in FEATURE_COLUMNS
        ):
            raise ValueError("Feature values must be finite.")

        if (features["TX_AMOUNT"] <= 0).any():
            raise ValueError("TX_AMOUNT must be greater than zero.")

        probability = float(self.model.predict_proba(features)[0, 1])
        threshold = self.threshold

        return {
    "fraud_probability": round(probability, 6),
    "threshold": threshold,
    "is_flagged": probability >= threshold,
    "model": self.model_name,
    "version": self.version,
}
