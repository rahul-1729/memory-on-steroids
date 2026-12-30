
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from memory_on_steroids.adaptive.coordinator import AdaptiveLearningCoordinator
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.in_memory import InMemoryAdaptiveStateStore
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.models import AdaptiveFeedback, Memory
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import DecayStrategy, FeedbackSource, MemoryType


def test_adaptive_learning_influences_lifecycle_and_retrieval():
    now = datetime(2026, 12, 31, tzinfo=UTC)
    memory_id = uuid4()

    # 1. Create and store an episodic memory.
    memory = Memory(
        id=str(memory_id),
        content="The user prefers Python for AI development.",
        memory_type=MemoryType.EPISODIC,
        importance=0.8,
        access_count=3,
        created_at=now - timedelta(days=10),
        last_accessed_at=now - timedelta(days=2),
    )

    store = InMemoryStore()
    store.add(memory)

    # 2. Initialize adaptive learning components.
    state_store = InMemoryAdaptiveStateStore()

    coordinator = AdaptiveLearningCoordinator(
        learner=AdaptiveLearner(),
        feature_extractor=AdaptiveFeatureExtractor(),
        state_store=state_store,
    )

    # 3. Submit five independent usefulness feedback samples.
    for index in range(5):
        feedback = AdaptiveFeedback(
            memory_id=memory_id,
            usefulness=0.9,
            confidence=1.0,
            source=FeedbackSource.EXPLICIT_USER,
            created_at=now + timedelta(seconds=index),
        )

        coordinator.learn(
            memory,
            feedback,
            agent_id="agent-1",
            now=now,
            decay_rate=0.1,
        )

    # 4. Verify that the learned model was persisted.
    learned_model = state_store.load("agent-1")

    assert learned_model is not None
    assert learned_model.sample_count == 5

    # 5. Initialize adaptive lifecycle scoring.
    adaptive_strategy = AdaptiveStrategy(
        state_store=state_store,
        min_samples=5,
    )

    lifecycle_engine = LifecycleEngine(
        config=MemoryConfig(
            decay_strategy=DecayStrategy.ADAPTIVE,
        ),
        adaptive_strategy=adaptive_strategy,
    )

    adaptive_score = lifecycle_engine.score(
        memory,
        now=now,
        agent_id="agent-1",
    )

    # 6. Compare against the baseline model.
    baseline_strategy = AdaptiveStrategy(
        state_store=InMemoryAdaptiveStateStore(),
        min_samples=5,
    )

    baseline_lifecycle = LifecycleEngine(
        config=MemoryConfig(
            decay_strategy=DecayStrategy.ADAPTIVE,
        ),
        adaptive_strategy=baseline_strategy,
    )

    baseline_score = baseline_lifecycle.score(
        memory,
        now=now,
        agent_id="agent-1",
    )

    assert adaptive_score != baseline_score

    # 7. Verify retrieval works with the learned adaptive model.
    retrieval_engine = RetrievalEngine(
        store=store,
        lifecycle_engine=lifecycle_engine,
    )

    results = retrieval_engine.retrieve(
        now=now,
        agent_id="agent-1",
    )

    assert results == [memory]
