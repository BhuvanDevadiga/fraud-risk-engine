
from src.features.online_features import OnlineFeatureBuilder


class OnlineFraudService:
    """Combine online feature generation with the existing predictor."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.feature_builder = OnlineFeatureBuilder()

    def predict(self, transaction):
        features = self.feature_builder.build_features(transaction)

        
        result = self.predictor.predict_one(features)

        
        self.feature_builder.update_history(transaction)

        return result
