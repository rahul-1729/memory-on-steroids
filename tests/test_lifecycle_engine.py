from datetime import UTC, datetime

import pytest

from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.lifecycle.strategies.exponential import ExponentialStrategy
from memory_on_steroids.lifecycle.strategies.hybrid import HybridStrategy
from memory_on_steroids.models import AdaptiveModel
from memory_on_steroids.models.memory import Memory
from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent
from memory_on_steroids.types.decay_strategy import DecayStrategy
from memory_on_steroids.types.memory_type import MemoryType


class RecordingObserver(EventObserver):
    def __init__(self):
        self.events: list[ObservabilityEvent] = []

    def on_event(self, event: ObservabilityEvent) -> None:
        self.events.append(event)

def test_lifecycle_engine_returns_one_when_decay_is_disabled():
    memory = Memory(
        content="Python is a programming language.",
        memory_type=MemoryType.WORKING
    )

    config = MemoryConfig(enable_decay=False)

    engine = LifecycleEngine(config=config)

    score = engine.score(memory, now=datetime.now(UTC))

    assert score==1.0

def test_lifecycle_engine_uses_hybrid_by_default():
    engine = LifecycleEngine(config=MemoryConfig())

    assert isinstance(engine._get_strategy(), HybridStrategy)

def test_lifecycle_engine_uses_exponential_when_configured():
    config = MemoryConfig(decay_strategy=DecayStrategy.EXPONENTIAL)

    engine = LifecycleEngine(config=config)

    assert isinstance(engine._get_strategy(), ExponentialStrategy)

@pytest.mark.parametrize(
    "memory_type",
    [MemoryType.SEMANTIC, MemoryType.PROCEDURAL]
)

def test_lifecycle_engine_does_not_decay_persistent_memory_by_default(
    memory_type
):
    memory=Memory(
        content="Important long-term knowledge.",
        memory_type=memory_type,
        created_at=datetime(2025,1,1,tzinfo=UTC)
    )

    engine = LifecycleEngine(config = MemoryConfig())

    score= engine.score(
        memory,
        now = datetime(2026,1,1,tzinfo=UTC),
    )

    assert score == 1.0

@pytest.mark.parametrize(
    "memory_type",
    [MemoryType.SEMANTIC, MemoryType.PROCEDURAL]
)
def test_explicit_decay_rate_enables_decay_for_persistent_memory(memory_type):
    memory = Memory(
        content ="Knowledge with an explicit decay policy",
        memory_type = memory_type,
        decay_rate=0.5,
        created_at=datetime(2025,1,1,tzinfo=UTC)
    )

    engine = LifecycleEngine(config=MemoryConfig())

    score = engine.score(
        memory,
        now=datetime(2026,1,1,tzinfo=UTC)
    )

    assert score < 1.0

@pytest.mark.parametrize(
    "memory_type",
    [MemoryType.WORKING, MemoryType.EPISODIC]
)
def test_lifecycle_engine_applies_decay_to_eligible_memory_types(memory_type):
    memory = Memory(
        content="Test Memory",
        memory_type=memory_type,
        created_at=datetime(2021,1,1,tzinfo=UTC)
    )

    engine = LifecycleEngine(config=MemoryConfig())

    score = engine.score(
        memory,
        now = datetime(2026,1,1,tzinfo=UTC)
    )

    assert 0.0<=score < 1.0

def test_lifecycle_engine_uses_memory_decay_rate_override():
    memory=Memory(
        content="Test Memory",
        memory_type=MemoryType.WORKING,
        decay_rate=0.5,
        created_at=datetime(2025,1,1,tzinfo=UTC)
    )

    engine = LifecycleEngine(config=MemoryConfig(default_decay_rate=0.1))

    score = engine.score(
        memory,
        now=datetime(2025,1,2,tzinfo=UTC),
    )

    expected_score = HybridStrategy().score(
        memory,
        now=datetime(2025,1,2,tzinfo=UTC),
        decay_rate=0.5
    )

    assert score == pytest.approx(expected_score)

def test_lifecycle_engine_rejects_naive_now():
    memory=Memory(
        content="Test Memory",
        memory_type=MemoryType.WORKING
    )

    engine = LifecycleEngine(config=MemoryConfig())

    with pytest.raises(ValueError, match="timezone-aware"):
        engine.score(
            memory,
            now = datetime(2025,1,1),
        )


def test_adaptive_strategy_scores_memory_with_agent_id():
    memory = Memory(
        content="Python is a programming language.",
        memory_type=MemoryType.WORKING,
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
    )

    state_store = InMemoryAdaptiveStateStore()
    state_store.save(
        "agent-1",
        AdaptiveModel(sample_count=5),
    )

    adaptive_strategy = AdaptiveStrategy(state_store)

    engine = LifecycleEngine(
        config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
        adaptive_strategy=adaptive_strategy,
    )

    score = engine.score(
        memory,
        now=datetime(2026, 1, 1, tzinfo=UTC),
        agent_id="agent-1",
    )

    assert 0.0 <= score <= 1.0


def test_adaptive_strategy_requires_agent_id():
    memory = Memory(
        content="Python is a programming language.",
        memory_type=MemoryType.WORKING,
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
    )

    state_store = InMemoryAdaptiveStateStore()
    adaptive_strategy = AdaptiveStrategy(state_store)

    engine = LifecycleEngine(
        config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
        adaptive_strategy=adaptive_strategy,
    )

    with pytest.raises(TypeError, match="agent_id must be a string"):
        engine.score(
            memory,
            now=datetime(2026, 1, 1, tzinfo=UTC),
        )
    with pytest.raises(ValueError, match="agent_id cannot be empty"):
        engine.score(
            memory,
            now=datetime(2026, 1, 1, tzinfo=UTC),
            agent_id="",
        )


@pytest.mark.parametrize(
    "memory_type",
    [MemoryType.SEMANTIC, MemoryType.PROCEDURAL],
)
def test_adaptive_batch_scoring_preserves_persistent_memories(memory_type):
    memory = Memory(
        content="Important long-term knowledge.",
        memory_type=memory_type,
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
    )

    state_store = InMemoryAdaptiveStateStore()
    adaptive_strategy = AdaptiveStrategy(state_store)

    engine = LifecycleEngine(
        config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
        adaptive_strategy=adaptive_strategy,
    )

    scores = engine.score_many(
        [memory],
        now=datetime(2026, 1, 1, tzinfo=UTC),
    )

    assert scores[memory.id] == 1.0


def test_adaptive_batch_scoring_respects_explicit_decay_override():
    memory = Memory(
        content="Knowledge with an explicit decay policy.",
        memory_type=MemoryType.SEMANTIC,
        decay_rate=0.5,
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
    )

    state_store = InMemoryAdaptiveStateStore()
    state_store.save(
        "agent-1",
        AdaptiveModel(sample_count=5),
    )

    adaptive_strategy = AdaptiveStrategy(state_store)

    engine = LifecycleEngine(
        config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
        adaptive_strategy=adaptive_strategy,
    )

    scores = engine.score_many(
        [memory],
        now=datetime(2026, 1, 1, tzinfo=UTC),
        agent_id="agent-1",
    )

    assert 0.0 <= scores[memory.id] <= 1.0
    assert scores[memory.id] != 1.0


def test_adaptive_batch_scoring_loads_model_once():
    class CountingStore(InMemoryAdaptiveStateStore):
        def __init__(self):
            super().__init__()
            self.load_count = 0

        def load(self, agent_id):
            self.load_count += 1
            return super().load(agent_id)

    state_store = CountingStore()
    state_store.save(
        "agent-1",
        AdaptiveModel(sample_count=5),
    )

    adaptive_strategy = AdaptiveStrategy(state_store)

    engine = LifecycleEngine(
        config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
        adaptive_strategy=adaptive_strategy,
    )

    memories = [
        Memory(
            content=f"Memory {index}",
            memory_type=MemoryType.EPISODIC,
            created_at=datetime(2025, 1, index + 1, tzinfo=UTC),
        )
        for index in range(3)
    ]

    scores = engine.score_many(
        memories,
        now=datetime(2026, 1, 1, tzinfo=UTC),
        agent_id="agent-1",
    )

    assert len(scores) == 3
    assert state_store.load_count == 1

def test_score_emits_started_event():
    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = LifecycleEngine(
        config=MemoryConfig(),
        event_emitter=emitter,
    )

    memory = Memory(
        content="Python is a programming language.",
        memory_type=MemoryType.WORKING,
    )

    engine.score(memory, now=datetime.now(UTC))

    assert observer.events[0].name == "lifecycle.scoring.started"
    assert observer.events[0].component == "lifecycle"
    assert observer.events[0].metadata["memory_id"] == memory.id

def test_score_emits_completed_event():
    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = LifecycleEngine(
        config=MemoryConfig(),
        event_emitter=emitter,
    )

    memory = Memory(
        content="Python is a programming language.",
        memory_type=MemoryType.WORKING,
    )

    score = engine.score(memory, now=datetime.now(UTC))

    assert observer.events[-1].name == "lifecycle.scoring.completed"
    assert observer.events[-1].metadata["score"] == score

def test_score_completion_contains_duration():
    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = LifecycleEngine(
        config=MemoryConfig(),
        event_emitter=emitter,
    )

    memory = Memory(
        content="Python is a programming language.",
        memory_type=MemoryType.WORKING,
    )

    engine.score(memory, now=datetime.now(UTC))

    completed_event = observer.events[-1]

    assert completed_event.metadata["duration_ms"] >= 0

def test_score_works_without_event_emitter():
    engine = LifecycleEngine(config=MemoryConfig())

    memory = Memory(
        content="Python is a programming language.",
        memory_type=MemoryType.WORKING,
    )

    score = engine.score(memory, now=datetime.now(UTC))

    assert 0.0 <= score <= 1.0

def test_score_emits_completed_event_when_decay_disabled():
    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = LifecycleEngine(
        config=MemoryConfig(enable_decay=False),
        event_emitter=emitter,
    )

    memory = Memory(
        content="Important information.",
        memory_type=MemoryType.WORKING,
    )

    score = engine.score(memory, now=datetime.now(UTC))

    assert score == 1.0
    assert [event.name for event in observer.events] == [
        "lifecycle.scoring.started",
        "lifecycle.scoring.completed",
    ]

def test_score_many_emits_completed_for_persistent_memories():
    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = LifecycleEngine(
        config=MemoryConfig(),
        event_emitter=emitter,
    )

    memories = [
        Memory(
            content="Python knowledge",
            memory_type=MemoryType.SEMANTIC,
        ),
        Memory(
            content="How to deploy an application",
            memory_type=MemoryType.PROCEDURAL,
        ),
    ]

    scores = engine.score_many(memories, now=datetime.now(UTC))

    batch_events = [
        event.name
        for event in observer.events
        if event.name.startswith("lifecycle.batch_scoring.")
    ]

    assert len(scores) == 2
    assert batch_events == [
        "lifecycle.batch_scoring.started",
        "lifecycle.batch_scoring.completed",
    ]
