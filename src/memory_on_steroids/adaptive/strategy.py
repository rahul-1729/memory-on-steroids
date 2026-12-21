import math
from datetime import datetime

from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.models import AdaptiveModel, Memory


class AdaptiveStrategy:
    """Predict memory lifecycle priority using an adaptive logistic regression model."""

    def __init__(
    self,
    model: AdaptiveModel,
    feature_extractor: AdaptiveFeatureExtractor | None = None,
    *,
    baseline_model: AdaptiveModel | None = None,
    min_samples: int = 5,
) -> None:
        if not isinstance(model, AdaptiveModel):
            raise TypeError("model must be an AdaptiveModel")

        if baseline_model is not None and not isinstance(
            baseline_model, AdaptiveModel
        ):
            raise TypeError("baseline_model must be an AdaptiveModel")

        if isinstance(min_samples, bool) or not isinstance(min_samples, int):
            raise TypeError("min_samples must be an integer")

        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")

        if feature_extractor is None:
            feature_extractor = AdaptiveFeatureExtractor()

        if not isinstance(feature_extractor, AdaptiveFeatureExtractor):
            raise TypeError(
                "feature_extractor must be an AdaptiveFeatureExtractor"
            )

        self.model = model
        self.baseline_model = (
    baseline_model if baseline_model is not None else AdaptiveModel()
)
        self.feature_extractor = feature_extractor
        self.min_samples = min_samples

    def _get_active_model(self) -> AdaptiveModel:
        if self.model.sample_count < self.min_samples:
            return self.baseline_model

        return self.model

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

        active_model = self._get_active_model()

        weighted_sum = active_model.bias

        for feature_name, feature_value in features.items():
            weighted_sum += (
                active_model.weights[feature_name] * feature_value
            )
        return self._sigmoid(weighted_sum)