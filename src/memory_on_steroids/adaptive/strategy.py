import math
from datetime import datetime

from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.models import AdaptiveModel, Memory


class AdaptiveStrategy:
    """Predict memory lifecycle priority using an adaptive logistic regression model."""

    def __init__(self,
                 model: AdaptiveModel,
                 feature_extractor: AdaptiveFeatureExtractor | None = None) -> None:
        if not isinstance(model,AdaptiveModel):
            raise TypeError("model must be an AdaptiveModel")

        if feature_extractor is None:
            feature_extractor = AdaptiveFeatureExtractor()

        if not isinstance(feature_extractor, AdaptiveFeatureExtractor):
            raise TypeError(
                "feature_extractor must be an AdaptiveFeatureExtractor"
            )
        self.model = model
        self.feature_extractor = feature_extractor

    @staticmethod
    def _sigmoid(value: float) -> float:
        """Calculate sigmoid without exponential overflow."""

        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))

        exp_value = math.exp(value)
        return exp_value / (1.0+exp_value)

    def score(
            self,
            memory: Memory,
            *,
            now: datetime,
            decay_rate: float,
    )-> float:
        features = self.feature_extractor.extract(
            memory,
            now=now,
            decay_rate = decay_rate
        )

        weighted_sum = self.model.bias

        for feature_name , feature_value in features.items():
            weighted_sum += (
                self.model.weights[feature_name]*feature_value
            )

        return self._sigmoid(weighted_sum)