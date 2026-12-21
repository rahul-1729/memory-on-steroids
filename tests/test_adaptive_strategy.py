
from datetime import UTC, datetime, timedelta

import pytest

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
def model():
    return AdaptiveModel()


@pytest.fixture
def strategy(model):
    return AdaptiveStrategy(model)


def test_returns_score_between_zero_and_one(strategy, memory, now):
    score = strategy.score(
        memory,
        now=now,
        decay_rate=0.1,
    )

    assert 0.0 <= score <= 1.0


def test_uses_all_model_weights(memory, now):
    model = AdaptiveModel(
        weights={
            "creation_age": 1.0,
            "last_access_age": 2.0,
            "importance": 3.0,
            "access_frequency": 4.0,
        },
        bias=0.5,
        sample_count=5
    )

    strategy = AdaptiveStrategy(model)

    features = strategy.feature_extractor.extract(
        memory,
        now=now,
        decay_rate=0.1,
    )

    weighted_sum = (
        0.5
        + features["creation_age"] * 1.0
        + features["last_access_age"] * 2.0
        + features["importance"] * 3.0
        + features["access_frequency"] * 4.0
    )

    expected_score = 1 / (1 + __import__("math").exp(-weighted_sum))

    score = strategy.score(memory, now=now, decay_rate=0.1)

    assert score == pytest.approx(expected_score)


def test_uses_model_bias(memory, now):
    model = AdaptiveModel(bias=2.0, sample_count=5)
    strategy = AdaptiveStrategy(model)

    score = strategy.score(memory, now=now, decay_rate=0.1)

    assert score > 0.5


def test_higher_bias_produces_higher_score(memory, now):
    low_bias_strategy = AdaptiveStrategy(AdaptiveModel(bias=-1.0, sample_count=5))
    high_bias_strategy = AdaptiveStrategy(AdaptiveModel(bias=1.0, sample_count=5))

    low_score = low_bias_strategy.score(
        memory,
        now=now,
        decay_rate=0.1,
    )

    high_score = high_bias_strategy.score(
        memory,
        now=now,
        decay_rate=0.1,
    )

    assert high_score > low_score


def test_rejects_invalid_model():
    with pytest.raises(TypeError, match="model must be an AdaptiveModel"):
        AdaptiveStrategy("invalid-model")


def test_rejects_invalid_feature_extractor(model):
    with pytest.raises(
        TypeError,
        match="feature_extractor must be an AdaptiveFeatureExtractor",
    ):
        AdaptiveStrategy(model, feature_extractor="invalid-extractor")


@pytest.mark.parametrize(
    "bias",
    [1000.0, 10000.0, 1e100],
)
def test_handles_large_positive_weighted_sum(memory, now, bias):
    strategy = AdaptiveStrategy(AdaptiveModel(bias=bias, sample_count=5))

    score = strategy.score(memory, now=now, decay_rate=0.1)

    assert score == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bias",
    [-1000.0, -10000.0, -1e100],
)
def test_handles_large_negative_weighted_sum(memory, now, bias):
    strategy = AdaptiveStrategy(AdaptiveModel(bias=bias, sample_count=5))

    score = strategy.score(memory, now=now, decay_rate=0.1)

    assert score == pytest.approx(0.0)


def test_prediction_does_not_mutate_memory(memory, now):
    original_content = memory.content
    original_importance = memory.importance
    original_access_count = memory.access_count
    original_updated_at = memory.updated_at

    strategy = AdaptiveStrategy(AdaptiveModel())

    strategy.score(memory, now=now, decay_rate=0.1)

    assert memory.content == original_content
    assert memory.importance == original_importance
    assert memory.access_count == original_access_count
    assert memory.updated_at == original_updated_at


def test_prediction_does_not_mutate_model(memory, now):
    model = AdaptiveModel()
    original_weights = model.weights.copy()
    original_bias = model.bias
    original_sample_count = model.sample_count

    strategy = AdaptiveStrategy(model)

    strategy.score(memory, now=now, decay_rate=0.1)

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
    memory, now, sample_count
):
    baseline_model = AdaptiveModel(bias=2.0)
    learned_model = AdaptiveModel(
        bias=-2.0,
        sample_count=sample_count,
    )

    strategy = AdaptiveStrategy(
        learned_model,
        baseline_model=baseline_model,
        min_samples=5,
    )

    baseline_control = AdaptiveStrategy(
        AdaptiveModel(
            weights=baseline_model.weights.copy(),
            bias=baseline_model.bias,
            sample_count=5,
        )
    )

    actual = strategy.score(memory, now=now, decay_rate=0.1)
    expected = baseline_control.score(memory, now=now, decay_rate=0.1)

    assert actual == pytest.approx(expected)

@pytest.mark.parametrize("sample_count", [5, 6])
def test_uses_learned_model_at_minimum_samples(
    memory, now, sample_count
):
    baseline_model = AdaptiveModel(bias=-2.0)
    learned_model = AdaptiveModel(
        bias=2.0,
        sample_count=sample_count,
    )

    strategy = AdaptiveStrategy(
        learned_model,
        baseline_model=baseline_model,
        min_samples=5,
    )

    learned_control = AdaptiveStrategy(
        AdaptiveModel(
            weights=learned_model.weights.copy(),
            bias=learned_model.bias,
            sample_count=5,
        )
    )

    actual = strategy.score(memory, now=now, decay_rate=0.1)
    expected = learned_control.score(
        memory, now=now, decay_rate=0.1
    )

    assert actual == pytest.approx(expected)