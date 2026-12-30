from datetime import datetime
from time import perf_counter

from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.base import AdaptiveStateStore
from memory_on_steroids.models import AdaptiveFeedback, AdaptiveModel, Memory
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent


class AdaptiveLearningCoordinator:
    """Coordinate adaptive learning and model persistence."""

    def __init__(
            self,
            learner: AdaptiveLearner,
            feature_extractor: AdaptiveFeatureExtractor,
            state_store: AdaptiveStateStore,
            event_emitter: EventEmitter | None = None,

    )-> None:
        if not isinstance(learner,AdaptiveLearner):
            raise TypeError("learner must be an AdaptiveLearner")

        if not isinstance(feature_extractor, AdaptiveFeatureExtractor):
            raise TypeError(
                "feature_extractor must be an AdaptiveFeatureExtractor"
            )

        if not isinstance(state_store, AdaptiveStateStore):
            raise TypeError("state_store must be an AdaptiveStateStore")

        if event_emitter is not None and not isinstance(event_emitter, EventEmitter):
            raise TypeError("event_emitter must be an EventEmitter")

        self.event_emitter = event_emitter
        self.learner=learner
        self.feature_extractor=feature_extractor
        self.state_store = state_store

    def _emit_failed(
        self,
        start_time: float,
        agent_id: str,
        memory_id: str,
        error: Exception,
    ) -> None:
        if self.event_emitter is None:
            return

        self.event_emitter.emit(
            ObservabilityEvent(
                name="adaptive_learning.failed",
                component="adaptive_learning",
                metadata={
                    "agent_id": agent_id,
                    "memory_id": memory_id,
                    "error_type": type(error).__name__,
                    "duration_ms": (perf_counter() - start_time) * 1000,
                },
            )
        )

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

        start_time = perf_counter()

        try:
            if self.event_emitter is not None:
                self.event_emitter.emit(
                    ObservabilityEvent(
                        name="adaptive_learning.started",
                        component="adaptive_learning",
                        metadata={
                            "agent_id": agent_id,
                            "memory_id": memory.id,
                        },
                    )
                )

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

            if self.event_emitter is not None:
                self.event_emitter.emit(
                    ObservabilityEvent(
                        name="adaptive_learning.feedback_processed",
                        component="adaptive_learning",
                        metadata={
                            "agent_id": agent_id,
                            "memory_id": memory.id,
                        },
                    )
                )

            self.state_store.save(agent_id, updated_model)

            if self.event_emitter is not None:
                self.event_emitter.emit(
                    ObservabilityEvent(
                        name="adaptive_learning.completed",
                        component="adaptive_learning",
                        metadata={
                            "agent_id": agent_id,
                            "memory_id": memory.id,
                            "duration_ms": (perf_counter() - start_time) * 1000,
                        },
                    )
                )

            return updated_model

        except Exception as error:
            self._emit_failed(
                start_time,
                agent_id,
                memory.id,
                error,
            )
            raise