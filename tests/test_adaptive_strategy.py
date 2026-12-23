
import math
from datetime import UTC, datetime, timedelta

import pytest

from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.models import AdaptiveModel, Memory
from memory_on_steroids.types import MemoryType


@pytest.fixture
def now():
    return datetime(2026, 12, 21, 12, 0, tzinfo=UTC)


@pytest.fixture
def memory(now):
    return Memory(
        content="User prefers Python",
        memory_type=MemoryType.SEMANTIC,
        created_at=now - timedelta(days=5),
        updated_at=now - timedelta(days=5),
        importance=0.8,
        access_count=10,
        last_accessed_at=now - timedelta(days=2),
    )


@pytest.fixture
def state_store():
    return InMemoryAdaptiveStateStore()


@pytest.fixture
def model():
    return AdaptiveModel(sample_count=5)


@pytest.fixture
def strategy(state_store, model):
    state_store.save("agent-1", model)
    return AdaptiveStrategy(state_store)


def test_returns_score_between_zero_and_one(strategy, memory, now):
    score = strategy.score(
        memory,
        now=now,
        decay_rate=0.1,
        agent_id="agent-1",
    )

    assert 0.0 <= score <= 1.0


def test_uses_all_model_weights(memory, now, state_store):
    model = AdaptiveModel(
        weights={
            "creation_age": 1.0,
            "last_access_age": 2.0,
            "importance": 3.0,
            "access_frequency": 4.0,
        },
        bias=0.5,
        sample_count=5,
    )
    state_store.save("agent-1", model)
    strategy = AdaptiveStrategy(state_store)

    features = strategy.feature_extractor.extract(
        memory,
        now=now,
        decay_rate=0.1,
    )

    weighted_sum = (
        0.5
        + features["creation_age"]
        + features["last_access_age"] * 2.0
        + features["importance"] * 3.0
        + features["access_frequency"] * 4.0
    )

    expected_score = 1 / (1 + math.exp(-weighted_sum))

    score = strategy.score(
        memory,
        now=now,
        decay_rate=0.1,
        agent_id="agent-1",
    )

    assert score == pytest.approx(expected_score)


def test_uses_model_bias(memory, now, state_store):
    state_store.save("agent-1", AdaptiveModel(bias=2.0, sample_count=5))
    strategy = AdaptiveStrategy(state_store)

    score = strategy.score(
        memory,
        now=now,
        decay_rate=0.1,
        agent_id="agent-1",
    )

    assert score > 0.5


def test_higher_bias_produces_higher_score(memory, now):
    low_store = InMemoryAdaptiveStateStore()
    high_store = InMemoryAdaptiveStateStore()

    low_store.save("agent-1", AdaptiveModel(bias=-1.0, sample_count=5))
    high_store.save("agent-1", AdaptiveModel(bias=1.0, sample_count=5))

    low_strategy = AdaptiveStrategy(low_store)
    high_strategy = AdaptiveStrategy(high_store)

    low_score = low_strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )
    high_score = high_strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    assert high_score > low_score


def test_rejects_invalid_state_store():
    with pytest.raises(TypeError, match="state_store must be an AdaptiveStateStore"):
        AdaptiveStrategy("invalid-store")


def test_rejects_invalid_feature_extractor(state_store):
    with pytest.raises(
        TypeError,
        match="feature_extractor must be an AdaptiveFeatureExtractor",
    ):
        AdaptiveStrategy(state_store, feature_extractor="invalid-extractor")


@pytest.mark.parametrize("bias", [1000.0, 10000.0, 1e100])
def test_handles_large_positive_weighted_sum(memory, now, state_store, bias):
    state_store.save("agent-1", AdaptiveModel(bias=bias, sample_count=5))
    strategy = AdaptiveStrategy(state_store)

    score = strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    assert score == pytest.approx(1.0)


@pytest.mark.parametrize("bias", [-1000.0, -10000.0, -1e100])
def test_handles_large_negative_weighted_sum(memory, now, state_store, bias):
    state_store.save("agent-1", AdaptiveModel(bias=bias, sample_count=5))
    strategy = AdaptiveStrategy(state_store)

    score = strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    assert score == pytest.approx(0.0)


def test_prediction_does_not_mutate_memory(memory, now, strategy):
    original_content = memory.content
    original_importance = memory.importance
    original_access_count = memory.access_count
    original_updated_at = memory.updated_at

    strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    assert memory.content == original_content
    assert memory.importance == original_importance
    assert memory.access_count == original_access_count
    assert memory.updated_at == original_updated_at


def test_prediction_does_not_mutate_model(memory, now, state_store):
    model = AdaptiveModel(sample_count=5)
    original_weights = model.weights.copy()
    original_bias = model.bias
    original_sample_count = model.sample_count

    state_store.save("agent-1", model)
    strategy = AdaptiveStrategy(state_store)

    strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    assert model.weights == original_weights
    assert model.bias == original_bias
    assert model.sample_count == original_sample_count


def test_sigmoid_handles_zero():
    assert AdaptiveStrategy._sigmoid(0.0) == pytest.approx(0.5)


def test_sigmoid_handles_large_values():
    assert AdaptiveStrategy._sigmoid(1000.0) == pytest.approx(1.0)
    assert AdaptiveStrategy._sigmoid(-1000.0) == pytest.approx(0.0)


@pytest.mark.parametrize("sample_count", [0, 4])
def test_uses_baseline_model_before_minimum_samples(
    memory, now, state_store, sample_count
):
    baseline_model = AdaptiveModel(bias=2.0)
    learned_model = AdaptiveModel(bias=-2.0, sample_count=sample_count)

    state_store.save("agent-1", learned_model)
    strategy = AdaptiveStrategy(
        state_store,
        baseline_model=baseline_model,
        min_samples=5,
    )

    score = strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    control_store = InMemoryAdaptiveStateStore()
    control_store.save(
        "agent-1",
        AdaptiveModel(
            weights=baseline_model.weights.copy(),
            bias=baseline_model.bias,
            sample_count=5,
        ),
    )
    control_strategy = AdaptiveStrategy(control_store)

    expected = control_strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    assert score == pytest.approx(expected)


@pytest.mark.parametrize("sample_count", [5, 6])
def test_uses_learned_model_at_minimum_samples(
    memory, now, state_store, sample_count
):
    baseline_model = AdaptiveModel(bias=-2.0)
    learned_model = AdaptiveModel(bias=2.0, sample_count=sample_count)

    state_store.save("agent-1", learned_model)
    strategy = AdaptiveStrategy(
        state_store,
        baseline_model=baseline_model,
        min_samples=5,
    )

    score = strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    control_store = InMemoryAdaptiveStateStore()
    control_store.save(
        "agent-1",
        AdaptiveModel(
            weights=learned_model.weights.copy(),
            bias=learned_model.bias,
            sample_count=5,
        ),
    )
    control_strategy = AdaptiveStrategy(control_store)

    expected = control_strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )

    assert score == pytest.approx(expected)


def test_agents_use_independent_models(memory, now, state_store):
    state_store.save("agent-1", AdaptiveModel(bias=2.0, sample_count=5))
    state_store.save("agent-2", AdaptiveModel(bias=-2.0, sample_count=5))

    strategy = AdaptiveStrategy(state_store)

    score_a = strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-1"
    )
    score_b = strategy.score(
        memory, now=now, decay_rate=0.1, agent_id="agent-2"
    )

    assert score_a > score_b


def test_score_many_returns_scores_for_all_memories(
    memory, now, strategy
):
    second_memory = Memory(
        content="User prefers JavaScript",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=3),
        updated_at=now - timedelta(days=3),
    )

    scores = strategy.score_many(
        [memory, second_memory],
        now=now,
        default_decay_rate=0.1,
        agent_id="agent-1",
    )

    assert set(scores) == {memory.id, second_memory.id}
    assert all(0.0 <= score <= 1.0 for score in scores.values())


def test_score_many_loads_model_once(
    memory, now
):
    class CountingStore(InMemoryAdaptiveStateStore):
        def __init__(self):
            super().__init__()
            self.load_count = 0

        def load(self, agent_id):
            self.load_count += 1
            return super().load(agent_id)

    store = CountingStore()
    store.save("agent-1", AdaptiveModel(sample_count=5))
    strategy = AdaptiveStrategy(store)

    strategy.score_many(
        [memory, memory],
        now=now,
        default_decay_rate=0.1,
        agent_id="agent-1",
    )

    assert store.load_count == 1


def test_score_many_respects_per_memory_decay_rate(memory, now, state_store):
    memory.decay_rate = 0.5
    state_store.save("agent-1", AdaptiveModel(sample_count=5))
    strategy = AdaptiveStrategy(state_store)

    scores = strategy.score_many(
        [memory],
        now=now,
        default_decay_rate=0.1,
        agent_id="agent-1",
    )

    expected = strategy.score(
        memory,
        now=now,
        decay_rate=0.5,
        agent_id="agent-1",
    )

    assert scores[memory.id] == pytest.approx(expected)
