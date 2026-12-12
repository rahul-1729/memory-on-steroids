from datetime import UTC, datetime, timedelta

import pytest

from memory_on_steroids.lifecycle.base import LifecycleStrategy
from memory_on_steroids.lifecycle.strategies.hybrid import HybridStrategy
from memory_on_steroids.models.memory import Memory
from memory_on_steroids.types.memory_type import MemoryType


class DummyStrategy(LifecycleStrategy):
    def score(self,memory: Memory,*,now:datetime, decay_rate: float)->float:
        return 0.8

class IncompleteStrategy(LifecycleStrategy):
    pass

def test_lifecycle_strategy_can_be_implemented():
    strategy = DummyStrategy()
    memory = Memory(
        content="Test Memory",
        memory_type = MemoryType.EPISODIC
    )

    score = strategy.score(memory, now=datetime.now(UTC), decay_rate=0.1)


    assert score == 0.8

def test_lifecycle_strategy_cannot_be_instantiated_without_score():
    with pytest.raises(TypeError):
        IncompleteStrategy()

def create_memory(*, created_at: datetime, importance: float=0.5, access_count: int =0, last_accessed_at: datetime | None=None)->Memory:
    return Memory(content="Test Memory", memory_type=MemoryType.EPISODIC, created_at=created_at, importance = importance, access_count=access_count, last_accessed_at = last_accessed_at)

def test_hybrid_strategy_returns_one_for_new_memory():
    now = datetime.now(UTC)
    memory = create_memory(created_at=now)

    score = HybridStrategy().score(
        memory, now =now, decay_rate=0.1
    )

    assert score ==1.0

def test_hybrid_strategy_returns_one_when_decay_rate_is_zero():
    now = datetime.now(UTC)
    memory = create_memory(created_at=now-timedelta(days=100))

    score = HybridStrategy().score(
        memory, now=now, decay_rate=0.0
    )

    assert score == 1.0

def test_hybrid_strategy_score_decreases_with_age():
    now = datetime.now(UTC)

    recent_memory = create_memory(created_at=now-timedelta(days=5))

    old_memory = create_memory(created_at=now-timedelta(days=30))

    strategy = HybridStrategy()

    recent_score = strategy.score(
        recent_memory, now=now, decay_rate=0.1
    )

    old_score = strategy.score(
        old_memory, now=now, decay_rate=0.1
    )

    assert recent_score > old_score

def test_recently_accessed_old_memory_scores_higher():
    now = datetime.now(UTC)

    old_unused = create_memory( created_at = now - timedelta(days=100),
    access_count=1 )

    old_recently_accessed = create_memory(
        created_at = now - timedelta(days=100),
        access_count=1,
        last_accessed_at=now-timedelta(days=1)
    )

    strategy = HybridStrategy()

    unused_score = strategy.score(
        old_unused, now=now, decay_rate=0.1
    )

    accessed_score = strategy.score(
        old_recently_accessed, now=now, decay_rate=0.1
    )

    assert accessed_score > unused_score

def test_higher_importance_increases_score():
    now = datetime.now(UTC)

    low_importance = create_memory(created_at = now-timedelta(days=30),
    importance=0.2
    )

    high_importance=create_memory(
        created_at = now-timedelta(days=30),
        importance=0.9
    )

    strategy = HybridStrategy()

    low_score = strategy.score(low_importance, now=now, decay_rate=0.1)

    high_score = strategy.score(
        high_importance, now=now, decay_rate=0.1
    )

    assert low_score < high_score

def test_higher_access_count_increases_score():
    now = datetime.now(UTC)

    rarely_accessed = create_memory(
        created_at = now - timedelta(days=30),
        access_count=1
    )

    frequently_accessed = create_memory(
        created_at=now-timedelta(days=30),
        access_count =20
    )

    strategy = HybridStrategy()

    low_score = strategy.score(
        rarely_accessed, now=now, decay_rate=0.1
    )

    high_score = strategy.score(
        frequently_accessed, now=now, decay_rate = 0.1
    )

    assert high_score > low_score

@pytest.mark.parametrize(("decay_rate","expected_error"),[(-0.1, ValueError),(float("nan"),ValueError),(float("inf"),ValueError),(float("-inf"),ValueError),(True, TypeError),("0.1",TypeError)])
def test_hybrid_strategy_rejects_invalid_decay_rates(decay_rate, expected_error):

    now = datetime.now(UTC)
    memory = create_memory(created_at=now)
    with pytest.raises(expected_error):
        HybridStrategy().score(
            memory,
            now=now,
            decay_rate = decay_rate
        )

def test_hybrid_strategy_rejects_naive_timestamp():
    now = datetime.now(UTC).replace(tzinfo=None)
    memory=create_memory(created_at=datetime.now(UTC))

    with pytest.raises(ValueError):
        HybridStrategy().score(
            memory,
            now=now,
            decay_rate=0.1
        )


def test_hybrid_strategy_rejects_time_before_creation():
    now = datetime.now(UTC)
    future_time = now + timedelta(days=1)
    memory = Memory(
        content="Test Memory",
        memory_type=MemoryType.SEMANTIC,
        created_at=future_time,
        updated_at=future_time
    )

    with pytest.raises(ValueError):
        HybridStrategy().score(
            memory,
            now=now,
            decay_rate=0.1
        )

def test_hybrid_strategy_rejects_time_before_last_access():
    now = datetime.now(UTC)
    memory = create_memory(
        created_at = now-timedelta(days=10),
        last_accessed_at = now+timedelta(days=1)
    )

    with pytest.raises(ValueError):
        HybridStrategy().score(
            memory,
            now=now,
            decay_rate=0.1
        )

def test_access_normalization_saturates():
    strategy=HybridStrategy()
    low_access=1/(1+strategy.ACCESS_SATURATION)
    high_access=1000/(1000+strategy.ACCESS_SATURATION)

    assert low_access<high_access
    assert high_access<1.0

def test_hybrid_strategy_preserves_retention_protection():
    now = datetime.now(UTC)
    memory = create_memory(
        created_at = now-timedelta(days=10000),
        importance=1.0,
        access_count=1000
    )

    score = HybridStrategy().score(
        memory,
        now=now,
        decay_rate=10.0
    )

    assert score>0.0