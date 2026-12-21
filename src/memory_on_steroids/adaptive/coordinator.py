from datetime import datetime

from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.base import AdaptiveStateStore
from memory_on_steroids.models import AdaptiveFeedback, AdaptiveModel, Memory


class AdaptiveLearningCoordinator:
    """Coordinate adaptive learning and model persistence."""

    def __init__(
            self,
            learner: AdaptiveLearner,
            feature_extractor: AdaptiveFeatureExtractor,
            state_store: AdaptiveStateStore,

    )-> None:
        if not isinstance(learner,AdaptiveLearner):
            raise TypeError("learner must be an AdaptiveLearner")

        if not isinstance(feature_extractor, AdaptiveFeatureExtractor):
            raise TypeError(
                "feature_extractor must be an AdaptiveFeatureExtractor"
            )

        if not isinstance(state_store, AdaptiveStateStore):
            raise TypeError("state_store must be an AdaptiveStateStore")

        self.learner=learner
        self.feature_extractor=feature_extractor
        self.state_store = state_store

    def learn(
            self,
            memory:Memory,
            feedback: AdaptiveFeedback,
            *,
            agent_id:str,
            now: datetime,
            decay_rate: float,
    ) -> AdaptiveModel:
        """Learn from feedback and persist the updated adaptive model."""

        if not isinstance(memory, Memory):
            raise TypeError("memory must be a Memory instance")

        if not isinstance(feedback, AdaptiveFeedback):
            raise TypeError("feedback must be an AdaptiveFeedback instance")
        if str(feedback.memory_id) != memory.id:
            raise ValueError("feedback memory_id does not match memory.id")

        model = self.state_store.load(agent_id)

        if model is None:
            model = AdaptiveModel()

        features = self.feature_extractor.extract(
            memory,
            now=now,
            decay_rate = decay_rate
        )

        updated_model = self.learner.update(
            model,
            features,
            feedback
        )

        self.state_store.save(agent_id, updated_model)

        return updated_model