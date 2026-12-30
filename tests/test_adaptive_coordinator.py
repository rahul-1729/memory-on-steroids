from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from memory_on_steroids.adaptive.coordinator import (
    AdaptiveLearningCoordinator,
)
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.models import (
    AdaptiveFeedback,
    AdaptiveModel,
    Memory,
)
from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent
from memory_on_steroids.types import FeedbackSource, MemoryType

# -------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------

class MockObserver(EventObserver):
    def __init__(self):
        self.events = []

    def on_event(self, event: ObservabilityEvent) -> None:
        self.events.append(event)

@pytest.fixture
def now():
    return datetime.now(UTC)


@pytest.fixture
def memory(now):
    return Memory(
        content="User prefers Python for backend development",
        memory_type=MemoryType.SEMANTIC,
        created_at=now - timedelta(days=5),
        updated_at=now - timedelta(days=5),
        importance=0.8,
        access_count=10,
        last_accessed_at=now - timedelta(days=2),
    )


@pytest.fixture
def feedback(memory, now):
    return AdaptiveFeedback(
        memory_id=UUID(memory.id),
        usefulness=0.9,
        confidence=0.8,
        source=FeedbackSource.EXPLICIT_USER,
        created_at=now,
        retrieval_id=uuid4(),
    )


@pytest.fixture
def state_store():
    return InMemoryAdaptiveStateStore()


@pytest.fixture
def coordinator(state_store):
    return AdaptiveLearningCoordinator(
        learner=AdaptiveLearner(),
        feature_extractor=AdaptiveFeatureExtractor(),
        state_store=state_store,
    )

@pytest.fixture
def observed_coordinator(state_store):
    emitter = EventEmitter()
    observer = MockObserver()
    emitter.register(observer)

    coordinator = AdaptiveLearningCoordinator(
        learner=AdaptiveLearner(),
        feature_extractor=AdaptiveFeatureExtractor(),
        state_store=state_store,
        event_emitter=emitter,
    )

    return coordinator, observer


# -------------------------------------------------------------------
# Constructor tests
# -------------------------------------------------------------------


def test_initializes_coordinator(coordinator, state_store):
    assert isinstance(coordinator.learner, AdaptiveLearner)
    assert isinstance(
        coordinator.feature_extractor,
        AdaptiveFeatureExtractor,
    )
    assert coordinator.state_store is state_store


def test_rejects_invalid_learner(state_store):
    with pytest.raises(TypeError, match="learner must be"):
        AdaptiveLearningCoordinator(
            learner="invalid",
            feature_extractor=AdaptiveFeatureExtractor(),
            state_store=state_store,
        )


def test_rejects_invalid_feature_extractor(state_store):
    with pytest.raises(TypeError, match="feature_extractor must be"):
        AdaptiveLearningCoordinator(
            learner=AdaptiveLearner(),
            feature_extractor="invalid",
            state_store=state_store,
        )


def test_rejects_invalid_state_store():
    with pytest.raises(TypeError, match="state_store must be"):
        AdaptiveLearningCoordinator(
            learner=AdaptiveLearner(),
            feature_extractor=AdaptiveFeatureExtractor(),
            state_store="invalid",
        )


# -------------------------------------------------------------------
# First learning event
# -------------------------------------------------------------------


def test_first_learning_event_creates_and_saves_model(
    coordinator, state_store, memory, feedback, now
):
    updated_model = coordinator.learn(
        memory,
        feedback,
        agent_id="agent-1",
        now=now,
        decay_rate=0.1,
    )

    saved_model = state_store.load("agent-1")

    assert isinstance(updated_model, AdaptiveModel)
    assert updated_model.sample_count == 1

    assert saved_model is not None
    assert saved_model.sample_count == 1
    assert saved_model.weights == updated_model.weights
    assert saved_model.bias == updated_model.bias


# -------------------------------------------------------------------
# Subsequent learning events
# -------------------------------------------------------------------


def test_subsequent_learning_event_updates_existing_model(
    coordinator, state_store, memory, feedback, now
):
    first_model = coordinator.learn(
        memory,
        feedback,
        agent_id="agent-1",
        now=now,
        decay_rate=0.1,
    )

    second_feedback = AdaptiveFeedback(
        memory_id=UUID(memory.id),
        usefulness=0.2,
        confidence=0.9,
        source=FeedbackSource.EXPLICIT_USER,
        created_at=now,
    )

    updated_model = coordinator.learn(
        memory,
        second_feedback,
        agent_id="agent-1",
        now=now,
        decay_rate=0.1,
    )

    saved_model = state_store.load("agent-1")

    assert updated_model.sample_count == 2
    assert saved_model is not None
    assert saved_model.sample_count == 2
    assert first_model.sample_count == 1


# -------------------------------------------------------------------
# Agent independence
# -------------------------------------------------------------------


def test_agents_have_independent_adaptive_models(
    coordinator, state_store, memory, feedback, now
):
    coordinator.learn(
        memory,
        feedback,
        agent_id="agent-1",
        now=now,
        decay_rate=0.1,
    )

    agent_1_model = state_store.load("agent-1")

    coordinator.learn(
        memory,
        feedback,
        agent_id="agent-2",
        now=now,
        decay_rate=0.1,
    )

    agent_2_model = state_store.load("agent-2")

    assert agent_1_model is not None
    assert agent_2_model is not None

    assert agent_1_model.sample_count == 1
    assert agent_2_model.sample_count == 1

    assert agent_1_model is not agent_2_model


# -------------------------------------------------------------------
# Input validation
# -------------------------------------------------------------------


def test_rejects_invalid_memory(coordinator, feedback, now):
    with pytest.raises(TypeError, match="memory must be"):
        coordinator.learn(
            "invalid",
            feedback,
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )


def test_rejects_invalid_feedback(coordinator, memory, now):
    with pytest.raises(TypeError, match="feedback must be"):
        coordinator.learn(
            memory,
            "invalid",
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )


def test_rejects_mismatched_memory_id(
    coordinator, memory, now
):
    invalid_feedback = AdaptiveFeedback(
        memory_id=uuid4(),
        usefulness=0.9,
        confidence=0.8,
        source=FeedbackSource.EXPLICIT_USER,
        created_at=now,
    )

    with pytest.raises(
        ValueError,
        match="feedback memory_id does not match",
    ):
        coordinator.learn(
            memory,
            invalid_feedback,
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )


# -------------------------------------------------------------------
# Failure handling
# -------------------------------------------------------------------


def test_does_not_save_model_when_feature_extraction_fails(
    coordinator, state_store, memory, feedback, now, monkeypatch
):
    def fail_extraction(*args, **kwargs):
        raise RuntimeError("Feature extraction failed")

    monkeypatch.setattr(
        coordinator.feature_extractor,
        "extract",
        fail_extraction,
    )

    with pytest.raises(
        RuntimeError,
        match="Feature extraction failed",
    ):
        coordinator.learn(
            memory,
            feedback,
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )

    assert state_store.load("agent-1") is None


def test_does_not_save_model_when_learning_fails(
    coordinator, state_store, memory, feedback, now, monkeypatch
):
    def fail_learning(*args, **kwargs):
        raise RuntimeError("Learning failed")

    monkeypatch.setattr(
        coordinator.learner,
        "update",
        fail_learning,
    )

    with pytest.raises(RuntimeError, match="Learning failed"):
        coordinator.learn(
            memory,
            feedback,
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )

    assert state_store.load("agent-1") is None

# -------------------------------------------------------------------
# Observability tests
# -------------------------------------------------------------------


def test_successful_learning_emits_expected_events(
    observed_coordinator, memory, feedback, now
):
    coordinator, observer = observed_coordinator

    coordinator.learn(
        memory,
        feedback,
        agent_id="agent-1",
        now=now,
        decay_rate=0.1,
    )

    event_names = [event.name for event in observer.events]

    assert event_names == [
        "adaptive_learning.started",
        "adaptive_learning.feedback_processed",
        "adaptive_learning.completed",
    ]


def test_started_event_contains_correct_metadata(
    observed_coordinator, memory, feedback, now
):
    coordinator, observer = observed_coordinator

    coordinator.learn(
        memory,
        feedback,
        agent_id="agent-1",
        now=now,
        decay_rate=0.1,
    )

    event = observer.events[0]

    assert event.metadata["agent_id"] == "agent-1"
    assert event.metadata["memory_id"] == memory.id


def test_completed_event_contains_duration(
    observed_coordinator, memory, feedback, now
):
    coordinator, observer = observed_coordinator

    coordinator.learn(
        memory,
        feedback,
        agent_id="agent-1",
        now=now,
        decay_rate=0.1,
    )

    event = observer.events[-1]

    assert event.name == "adaptive_learning.completed"
    assert event.metadata["duration_ms"] >= 0


def test_learning_failure_emits_failed_event(
    observed_coordinator, memory, feedback, now, monkeypatch
):
    coordinator, observer = observed_coordinator

    def fail_extraction(*args, **kwargs):
        raise RuntimeError("Feature extraction failed")

    monkeypatch.setattr(
        coordinator.feature_extractor,
        "extract",
        fail_extraction,
    )

    with pytest.raises(RuntimeError, match="Feature extraction failed"):
        coordinator.learn(
            memory,
            feedback,
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )

    event = observer.events[-1]

    assert event.name == "adaptive_learning.failed"
    assert event.metadata["agent_id"] == "agent-1"
    assert event.metadata["memory_id"] == memory.id
    assert event.metadata["error_type"] == "RuntimeError"
    assert event.metadata["duration_ms"] >= 0


def test_invalid_input_does_not_emit_events(
    observed_coordinator, feedback, now
):
    coordinator, observer = observed_coordinator

    with pytest.raises(TypeError, match="memory must be"):
        coordinator.learn(
            "invalid",
            feedback,
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )

    assert observer.events == []

def test_learning_failure_preserves_original_exception(
    observed_coordinator, memory, feedback, now, monkeypatch
):
    coordinator, observer = observed_coordinator

    original_error = RuntimeError("Original learning error")

    def fail_learning(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(
        coordinator.learner,
        "update",
        fail_learning,
    )

    with pytest.raises(RuntimeError) as exc_info:
        coordinator.learn(
            memory,
            feedback,
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )

    assert exc_info.value is original_error
    assert observer.events[-1].name == "adaptive_learning.failed"
    assert observer.events[-1].metadata["error_type"] == "RuntimeError"