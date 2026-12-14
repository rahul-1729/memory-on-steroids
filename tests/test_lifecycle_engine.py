from datetime import UTC, datetime

import pytest

from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.lifecycle.strategies.exponential import ExponentialStrategy
from memory_on_steroids.lifecycle.strategies.hybrid import HybridStrategy
from memory_on_steroids.models.memory import Memory
from memory_on_steroids.types.decay_strategy import DecayStrategy
from memory_on_steroids.types.memory_type import MemoryType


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