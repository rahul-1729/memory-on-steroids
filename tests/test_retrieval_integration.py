from datetime import UTC, datetime

import pytest

from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.models import AdaptiveModel, Memory
from memory_on_steroids.retrieval.base import MemoryRanker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.retrieval.fusion import RankFusion
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import DecayStrategy, MemoryType

NOW = datetime(2026, 12, 16, tzinfo=UTC)

class ReverseRanker(MemoryRanker):
    def rank(self, query:str, memories: list[Memory]) -> list[Memory]:
        return list(reversed(memories))

class RecordingLifecycleEngine:
    def __init__(self):
        self.received_now=None

    def score(self, memory: Memory, *, now: datetime) -> float:
        self.received_now = now
        return 1.0

def test_retrieval_without_ranking_preserves_storage_order():
    store = InMemoryStore()

    memory_a = Memory(
        content="Memory A",
        memory_type=MemoryType.EPISODIC
    )

    memory_b = Memory(
        content ="Memory B",
        memory_type=MemoryType.EPISODIC
    )

    store.add(memory_a)
    store.add(memory_b)

    engine = RetrievalEngine(store=store)

    results = engine.retrieve()

    assert results == [memory_a,memory_b]
def tes_retrieval_with_lifecycle_engine_ranks_by_lifecycle_score():
    store = InMemoryStore()

    old_memory = Memory(
        content ="Old episodic memory",
        memory_type=MemoryType.EPISODIC,
        created_at = datetime(2026,1,1,tzinfo=UTC)
    )

    recent_memory=Memory(
        content="Recent episodic memory",
        memory_type=MemoryType.EPISODIC,
        created_at = datetime(2026,12,1, tzinfo=UTC)
    )

    store.add(old_memory)
    store.add(recent_memory)

    lifecycle_engine = LifecycleEngine(config=MemoryConfig())

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=lifecycle_engine
    )

    results = engine.retrieve(now=NOW)
    assert results == [recent_memory,old_memory]
def test_retrieval_with_ranker_and_lifecycle_uses_rank_fusion():
    store = InMemoryStore()

    memory_a = Memory(
        content="Memory A",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026,12,3,tzinfo=UTC)
    )

    memory_b =Memory(
        content="Memory B",
        memory_type=MemoryType.EPISODIC,
        created_at=datetime(2026,12,2,tzinfo=UTC)
    )

    memory_c = Memory(
        content = "Memory C",
        memory_type = MemoryType.EPISODIC,
        created_at = datetime(2026,12,1,tzinfo=UTC)
    )

    store.add(memory_a)
    store.add(memory_b)
    store.add(memory_c)

    engine = RetrievalEngine(
        store=store,
        ranker=ReverseRanker(),
        lifecycle_engine=LifecycleEngine(config=MemoryConfig())
    )

    results = engine.retrieve(now=NOW)
    assert results == [memory_c,memory_a,memory_b]

def test_retrieval_with_custom_rank_fusion():
    store = InMemoryStore()

    memory_a = Memory(
        content = "Memory A",
        memory_type = MemoryType.EPISODIC,
        created_at = datetime(2026,12,3, tzinfo=UTC)
    )

    memory_b = Memory(
        content="Memory B",
        memory_type = MemoryType.EPISODIC,
        created_at = datetime(2026,12,2,tzinfo=UTC)
    )

    memory_c = Memory(
        content="Memory C",
        memory_type = MemoryType.EPISODIC,
        created_at = datetime(2026,12,1,tzinfo=UTC)
    )

    for memory in [memory_a,memory_b,memory_c]:
        store.add(memory)

    custom_fusion = RankFusion(
        relevance_weight=1.0,
        lifecycle_weight=10.0
    )

    engine = RetrievalEngine(
        store=store,
        ranker=ReverseRanker(),
        lifecycle_engine=LifecycleEngine(config=MemoryConfig()),
        rank_fusion=custom_fusion
    )

    results = engine.retrieve(now=NOW)

    assert results == [memory_a,memory_b, memory_c]

def test_retrieval_applies_pagination_after_lifecycle_ranking():
    store = InMemoryStore()

    memories = [
        Memory(
            content = f"Memory {day}",
            memory_type=MemoryType.EPISODIC,
            created_at=datetime(2026,12,day,tzinfo=UTC)
        )
        for day in [1,2,3,4]
    ]

    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=LifecycleEngine(config=MemoryConfig())
    )

    results = engine.retrieve(
        now = NOW,
        offset=1,
        limit=2
    )

    assert results == [memories[2],memories[1]]

def test_retrieval_applies_pagination_after_rank_fusion():
    store = InMemoryStore()

    memories = [
        Memory(
            content=f"Memory f{day}",
            memory_type = MemoryType.EPISODIC,
            created_at = datetime(2026,12,day,tzinfo=UTC)
        )

        for day in [1,2,3,4]
    ]

    for memory in memories:
        store.add(memory)

    engine = RetrievalEngine(
        store = store,
        ranker = ReverseRanker(),
        lifecycle_engine = LifecycleEngine(config=MemoryConfig()),
    )

    results=engine.retrieve(
        now=NOW,
        offset=1,
        limit=2
    )

    assert results == [memories[2],memories[1]]

def test_retrieval_rejects_naive_now_when_lifecycle_enabled():
    store = InMemoryStore()

    memory = Memory(
        content="Test episodic memory",
        memory_type = MemoryType.EPISODIC
    )

    store.add(memory)

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine=LifecycleEngine(config=MemoryConfig())
    )

    naive_now = datetime(2026,12,16)

    with pytest.raises(ValueError, match="timezone-aware"):
        engine.retrieve(now=naive_now)

def test_retrieval_uses_current_utc_time_when_is_omitted():
    store = InMemoryStore()

    memory = Memory(
        content="Test Memory",
        memory_type=MemoryType.EPISODIC
    )

    store.add(memory)

    lifecycle_engine = RecordingLifecycleEngine()

    engine = RetrievalEngine(
        store=store,
        lifecycle_engine = lifecycle_engine
    )

    before_retrieval = datetime.now(UTC)
    results = engine.retrieve()
    after_retrieval = datetime.now(UTC)

    assert results == [memory]

    assert lifecycle_engine.received_now is not None
    assert lifecycle_engine.received_now.tzinfo is not None
    assert lifecycle_engine.received_now.utcoffset().total_seconds()==0

    assert before_retrieval <= lifecycle_engine.received_now <=after_retrieval



def test_adaptive_retrieval_with_agent_id():
    store = InMemoryStore()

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


def test_adaptive_retrieval_rejects_missing_agent_id():
    store = InMemoryStore()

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


def test_adaptive_retrieval_supports_independent_agent_models():
    store = InMemoryStore()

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
