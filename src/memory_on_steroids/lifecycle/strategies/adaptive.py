import math
from collections.abc import Sequence
from datetime import datetime

from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.state.base import AdaptiveStateStore
from memory_on_steroids.lifecycle.base import LifecycleStrategy
from memory_on_steroids.models import AdaptiveModel, Memory


class AdaptiveStrategy(LifecycleStrategy):
    """Predict memory lifecycle priority using an agent-specific adaptive model."""

    def __init__(
            self,
            state_store: AdaptiveStateStore,
            feature_extractor: AdaptiveFeatureExtractor | None = None,
            *,
            baseline_model: AdaptiveModel | None = None,
            min_samples: int =5,
            ) -> None:
        if not isinstance(state_store,AdaptiveStateStore):
            raise TypeError("state_store must be an AdaptiveStateStore")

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

        self.state_store = state_store
        self.feature_extractor = feature_extractor
        self.baseline_model = (
            baseline_model if baseline_model is not None else AdaptiveModel()
        )

        self.min_samples = min_samples

    def _get_active_model(self, agent_id: str) -> AdaptiveModel:
        model = self.state_store.load(agent_id)

        if model is None or model.sample_count < self.min_samples:
            return self.baseline_model

        return model

    @staticmethod
    def _sigmoid(value: float) -> float:
        """Calculate sigmoid without exponential overflow."""

        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))

        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def _score_with_model(
            self,
            memory: Memory,
            model: AdaptiveModel,
            *,
            now: datetime,
            decay_rate: float,
    ) -> float:
        features = self.feature_extractor.extract(
            memory,
            now=now,
            decay_rate=decay_rate
        )
        
        weighted_sum = model.bias

        for feature_name, feature_value in features.items():
            weighted_sum += model.weights[feature_name]*feature_value

        return self._sigmoid(weighted_sum)

    def score(
            self,
            memory: Memory,
            *,
            now: datetime,
            decay_rate: float,
            agent_id: str,
    ) -> float:
        """Score one memory using the specified agent's adaptive model."""

        model = self._get_active_model(agent_id)

        return self._score_with_model(
            memory,
            model,
            now=now,
            decay_rate = decay_rate
        )

    def score_many(
            self,
            memories: Sequence[Memory],
            *,
            now: datetime,
            decay_rate: float,
            agent_id: str,
    ) -> dict[str, float]:
        """Score multiple memories after loading the agent's model once."""

        model = self._get_active_model(agent_id)

        return {
            memory.id: self._score_with_model(
                memory,
                model,
                now=now,
                decay_rate=decay_rate
            )
            for memory in memories
        }