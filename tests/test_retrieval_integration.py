from datetime import UTC, datetime

import pytest

from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.models import AdaptiveModel, Memory
from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent
from memory_on_steroids.retrieval.base import MemoryRanker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.retrieval.fusion import RankFusion
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import DecayStrategy, MemoryType

NOW = datetime(2026, 12, 16, tzinfo=UTC)


class ReverseRanker(MemoryRanker):
    def rank(self, query: str, memories: list[Memory]) -> list[Memory]:
        return list(reversed(memories))


class FirstMemoryRanker(MemoryRanker):
    def rank(self, query: str, memories: list[Memory]) -> list[Memory]:
        return list(memories)


class RecordingLifecycleEngine:
    def __init__(self):
        self.received_now = None

    def score(self, memory: Memory, *, now: datetime) -> float:
        self.received_now = now
        return 1.0

class RecordingObserver(EventObserver):
    def __init__(self):
        self.events: list[ObservabilityEvent] = []

    def on_event(self, event: ObservabilityEvent) -> None:
        self.events.append(event)


@pytest.fixture
def store():
    return InMemoryStore()


@pytest.fixture
def memories():
    return [
        Memory(
            content=f"Memory {day}",
            memory_type=MemoryType.EPISODIC,
            created_at=datetime(2026, 12, day, tzinfo=UTC),
        )
        for day in [1, 2, 3, 4]
    ]


# --------------------------------------------------
# Basic retrieval integration
# --------------------------------------------------

def test_retrieval_without_ranking_preserves_storage_order(store):
    memory_a = Memory(
        content="Memory A",
        memory_type=MemoryType.EPISODIC,
    )
    memory_b = Memory(
        content="Memory B",
        memory_type=MemoryType.EPISODIC,
    )

    store.add(memory_a)
    store.add(memory_b)

    engine = RetrievalEngine(store=store)

    results = engine.retrieve()

    assert results == [memory_a, memory_b]


def test_retrieval_with_lifecycle_engine_ranks_by_lifecycle_score(store):
    old_memory = Memory(
        content="Old episodic memory",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    recent_memory = Memory(
        content="Recent episodic memory",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
    )

    store.add(old_memory)
    store.add(recent_memory)

    lifecycle_engine = LifecycleEngine(config=MemoryConfig())

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=lifecycle_engine,
    )

    results = engine.retrieve(now=NOW)

    assert results == [recent_memory, old_memory]


def test_retrieval_with_ranker_and_lifecycle_uses_rank_fusion(store):
    memory_a = Memory(
        content="Memory A",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
    )

    memory_b = Memory(
        content="Memory B",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026, 12, 2, tzinfo=UTC),
    )

    memory_c = Memory(
        content="Memory C",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
    )

    for memory in [memory_a, memory_b, memory_c]:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        ranker=ReverseRanker(),
        lifecycle_engine=LifecycleEngine(config=MemoryConfig()),
    )

    results = engine.retrieve(now=NOW)

    assert results == [memory_c, memory_a, memory_b]


# --------------------------------------------------
# Multiple ranker integration
# --------------------------------------------------

def test_retrieval_supports_multiple_rankers(store, memories):
    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        rankers=[
            ReverseRanker(),
            FirstMemoryRanker(),
        ],
    )

    results = engine.retrieve()

    assert len(results) == len(memories)
    assert {memory.id for memory in results} == {
    memory.id for memory in memories
    }


def test_retrieval_combines_multiple_rankers_with_lifecycle(
    store,
    memories,
):
    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        rankers=[
            ReverseRanker(),
            FirstMemoryRanker(),
        ],
        lifecycle_engine=LifecycleEngine(config=MemoryConfig()),
    )

    results = engine.retrieve(now=NOW)

    assert len(results) == len(memories)
    assert {memory.id for memory in results} == {
    memory.id for memory in memories
    }


def test_retrieval_supports_empty_ranker_list(store, memories):
    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        rankers=[],
    )

    results = engine.retrieve()

    assert results == memories


def test_retrieval_rejects_ranker_and_rankers_together(store):
    with pytest.raises(ValueError, match="either ranker or rankers"):
        RetrievalEngine(
            store=store,
            ranker=ReverseRanker(),
            rankers=[FirstMemoryRanker()],
        )


# --------------------------------------------------
# Custom fusion
# --------------------------------------------------

def test_retrieval_accepts_custom_rank_fusion(store, memories):
    for memory in memories:
        store.add(memory)

    custom_fusion = RankFusion(k=30)

    engine = RetrievalEngine(
        store=store,
        rankers=[ReverseRanker(), FirstMemoryRanker()],
        rank_fusion=custom_fusion,
    )

    results = engine.retrieve()

    assert len(results) == len(memories)
    assert {memory.id for memory in results} == {
    memory.id for memory in memories
    }


# --------------------------------------------------
# Pagination
# --------------------------------------------------

def test_retrieval_applies_pagination_after_lifecycle_ranking(
    store,
    memories,
):
    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=LifecycleEngine(config=MemoryConfig()),
    )

    results = engine.retrieve(
        now=NOW,
        offset=1,
        limit=2,
    )

    assert results == [memories[2], memories[1]]


def test_retrieval_applies_pagination_after_rank_fusion(
    store,
    memories,
):
    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        ranker=ReverseRanker(),
        lifecycle_engine=LifecycleEngine(config=MemoryConfig()),
    )

    results = engine.retrieve(
        now=NOW,
        offset=1,
        limit=2,
    )

    assert results == [memories[2], memories[1]]


def test_retrieval_applies_pagination_after_multiple_rankers(
    store,
    memories,
):
    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        rankers=[
            ReverseRanker(),
            FirstMemoryRanker(),
        ],
    )

    results = engine.retrieve(
        offset=1,
        limit=2,
    )

    assert len(results) == 2
    assert {memory.id for memory in results}.issubset(
    {memory.id for memory in memories}
    )


# --------------------------------------------------
# Lifecycle time handling
# --------------------------------------------------

def test_retrieval_rejects_naive_now_when_lifecycle_enabled(store):
    memory = Memory(
        content="Test episodic memory",
        memory_type=MemoryType.EPISODIC,
    )

    store.add(memory)

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=LifecycleEngine(config=MemoryConfig()),
    )

    naive_now = datetime(2026, 12, 16)

    with pytest.raises(ValueError, match="timezone-aware"):
        engine.retrieve(now=naive_now)


def test_retrieval_uses_current_utc_time_when_omitted(store):
    memory = Memory(
        content="Test Memory",
        memory_type=MemoryType.EPISODIC,
    )

    store.add(memory)

    lifecycle_engine = RecordingLifecycleEngine()

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=lifecycle_engine,
    )

    before_retrieval = datetime.now(UTC)
    results = engine.retrieve()
    after_retrieval = datetime.now(UTC)

    assert results == [memory]

    assert lifecycle_engine.received_now is not None
    assert lifecycle_engine.received_now.tzinfo is not None
    assert lifecycle_engine.received_now.utcoffset().total_seconds() == 0

    assert (
        before_retrieval
        <= lifecycle_engine.received_now
        <= after_retrieval
    )


# --------------------------------------------------
# Adaptive retrieval
# --------------------------------------------------

def test_adaptive_retrieval_with_agent_id(store):
    memory = Memory(
        content="User prefers Python.",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    store.add(memory)

    state_store = InMemoryAdaptiveStateStore()
    state_store.save(
        "agent-1",
        AdaptiveModel(sample_count=5),
    )

    adaptive_strategy = AdaptiveStrategy(state_store)

    lifecycle_engine = LifecycleEngine(
        config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
        adaptive_strategy=adaptive_strategy,
    )

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=lifecycle_engine,
    )

    results = engine.retrieve(
        now=NOW,
        agent_id="agent-1",
    )

    assert results == [memory]


def test_adaptive_retrieval_rejects_missing_agent_id(store):
    memory = Memory(
        content="User prefers Python.",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    store.add(memory)

    state_store = InMemoryAdaptiveStateStore()
    adaptive_strategy = AdaptiveStrategy(state_store)

    lifecycle_engine = LifecycleEngine(
        config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
        adaptive_strategy=adaptive_strategy,
    )

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=lifecycle_engine,
    )

    with pytest.raises(TypeError, match="agent_id must be a string"):
        engine.retrieve(now=NOW)


def test_adaptive_retrieval_supports_independent_agent_models(store):
    memory = Memory(
        content="User prefers Python.",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    store.add(memory)

    state_store = InMemoryAdaptiveStateStore()

    state_store.save(
        "agent-1",
        AdaptiveModel(bias=5.0, sample_count=5),
    )
    state_store.save(
        "agent-2",
        AdaptiveModel(bias=-5.0, sample_count=5),
    )

    adaptive_strategy = AdaptiveStrategy(state_store)

    lifecycle_engine = LifecycleEngine(
        config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
        adaptive_strategy=adaptive_strategy,
    )

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=lifecycle_engine,
    )

    results_agent_1 = engine.retrieve(
        now=NOW,
        agent_id="agent-1",
    )

    results_agent_2 = engine.retrieve(
        now=NOW,
        agent_id="agent-2",
    )

    assert results_agent_1 == [memory]
    assert results_agent_2 == [memory]


# --------------------------------------------------
# Custom ranking weights
# --------------------------------------------------

def test_retrieval_applies_custom_ranking_weights(store, memories):
    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        rankers=[
            ReverseRanker(),
            FirstMemoryRanker(),
        ],
        ranking_weights=[10.0, 0.0],
    )

    results = engine.retrieve()

    assert results == list(reversed(memories))


@pytest.mark.parametrize(
    "weights",
    [
        "invalid",
        (1.0, 2.0),
        [1.0, -1.0],
        [1.0, float("nan")],
        [1.0, float("inf")],
        [True, 1.0],
    ],
)
def test_retrieval_rejects_invalid_ranking_weights(store, weights):
    with pytest.raises((TypeError, ValueError)):
        RetrievalEngine(
            store=store,
            rankers=[ReverseRanker(), FirstMemoryRanker()],
            ranking_weights=weights,
        )


def test_retrieval_rejects_mismatched_ranking_weights(store):
    with pytest.raises(ValueError, match="ranking_weights"):
        RetrievalEngine(
            store=store,
            rankers=[ReverseRanker(), FirstMemoryRanker()],
            ranking_weights=[1.0],
        )


def test_retrieval_requires_weights_for_all_ranking_sources(store):
    with pytest.raises(ValueError, match="ranking_weights"):
        RetrievalEngine(
            store=store,
            rankers=[ReverseRanker(), FirstMemoryRanker()],
            lifecycle_engine=RecordingLifecycleEngine(),
            ranking_weights=[1.0, 2.0],
        )


def test_retrieval_uses_equal_weights_by_default(store, memories):
    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        rankers=[
            ReverseRanker(),
            FirstMemoryRanker(),
        ],
    )

    results = engine.retrieve()

    assert len(results) == len(memories)
    assert {memory.id for memory in results} == {
        memory.id for memory in memories
    }


# --------------------------------------------------
# Retrieval observability integration
# --------------------------------------------------

def test_retrieval_works_without_event_emitter(store):
    memory = Memory(
        content="Test memory",
        memory_type=MemoryType.EPISODIC,
    )
    store.add(memory)

    engine = RetrievalEngine(store=store)

    results = engine.retrieve()

    assert results == [memory]


def test_retrieval_emits_started_event(store):
    memory = Memory(
        content="Test memory",
        memory_type=MemoryType.EPISODIC,
    )
    store.add(memory)

    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = RetrievalEngine(
        store=store,
        event_emitter=emitter,
    )

    engine.retrieve()

    assert observer.events[0].name == "retrieval.started"


def test_retrieval_emits_completed_event(store):
    memory = Memory(
        content="Test memory",
        memory_type=MemoryType.EPISODIC,
    )
    store.add(memory)

    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = RetrievalEngine(
        store=store,
        event_emitter=emitter,
    )

    engine.retrieve()

    assert observer.events[-1].name == "retrieval.completed"


def test_retrieval_completion_contains_duration(store):
    memory = Memory(
        content="Test memory",
        memory_type=MemoryType.EPISODIC,
    )
    store.add(memory)

    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = RetrievalEngine(
        store=store,
        event_emitter=emitter,
    )

    engine.retrieve()

    completed_event = observer.events[-1]

    assert completed_event.metadata["duration_ms"] >= 0


def test_retrieval_completion_contains_result_count(store):
    for index in range(3):
        store.add(
            Memory(
                content=f"Test memory {index}",
                memory_type=MemoryType.EPISODIC,
            )
        )

    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine = RetrievalEngine(
        store=store,
        event_emitter=emitter,
    )

    results = engine.retrieve(limit=2)

    completed_event = observer.events[-1]

    assert completed_event.metadata["result_count"] == len(results)
    assert completed_event.metadata["result_count"] == 2


def test_observability_preserves_retrieval_results(store):
    memory_a = Memory(
        content="Memory A",
        memory_type=MemoryType.EPISODIC,
    )
    memory_b = Memory(
        content="Memory B",
        memory_type=MemoryType.EPISODIC,
    )

    store.add(memory_a)
    store.add(memory_b)

    engine_without_observability = RetrievalEngine(store=store)

    emitter = EventEmitter()
    observer = RecordingObserver()
    emitter.register(observer)

    engine_with_observability = RetrievalEngine(
        store=store,
        event_emitter=emitter,
    )

    results_without_observability = engine_without_observability.retrieve()
    results_with_observability = engine_with_observability.retrieve()

    assert results_with_observability == results_without_observability
