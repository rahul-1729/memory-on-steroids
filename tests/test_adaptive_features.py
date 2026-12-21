
from datetime import UTC, datetime, timedelta

import pytest

from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType


@pytest.fixture
def extractor():
    return AdaptiveFeatureExtractor()


@pytest.fixture
def now():
    return datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


@pytest.fixture
def memory(now):
    return Memory(
        content="User prefers Python for backend development",
        memory_type=MemoryType.SEMANTIC,
        created_at=now - timedelta(days=5),
        importance=0.8,
        access_count=10,
        last_accessed_at=now - timedelta(days=2),
    )


def test_extract_returns_all_expected_features(extractor, memory, now):
    features = extractor.extract(
        memory,
        now=now,
        decay_rate=0.1,
    )

    assert set(features) == {
        "creation_age",
        "last_access_age",
        "importance",
        "access_frequency",
    }

    assert features["creation_age"] == pytest.approx(
        1 - 2.718281828459045 ** -0.5
    )
    assert features["last_access_age"] == pytest.approx(
        1 - 2.718281828459045 ** -0.2
    )
    assert features["importance"] == 0.8
    assert features["access_frequency"] == pytest.approx(10 / 15)


def test_newly_created_memory_has_zero_age_features(extractor, now):
    memory = Memory(
        content="New memory",
        memory_type=MemoryType.WORKING,
        created_at=now,
        updated_at=now
    )

    features = extractor.extract(
        memory,
        now=now,
        decay_rate=0.1,
    )

    assert features["creation_age"] == 0.0
    assert features["last_access_age"] == 0.0


def test_never_accessed_memory_uses_creation_time(
    extractor,
    now,
):
    memory = Memory(
        content="Never accessed memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=5),
        access_count=0,
        last_accessed_at=None,
    )

    features = extractor.extract(
        memory,
        now=now,
        decay_rate=0.1,
    )

    assert features["last_access_age"] == pytest.approx(
        features["creation_age"]
    )


def test_older_memory_has_higher_creation_staleness(extractor, now):
    recent_memory = Memory(
        content="Recent memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=2),
    )

    old_memory = Memory(
        content="Old memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=30),
    )

    recent_features = extractor.extract(
        recent_memory,
        now=now,
        decay_rate=0.1,
    )

    old_features = extractor.extract(
        old_memory,
        now=now,
        decay_rate=0.1,
    )

    assert old_features["creation_age"] > recent_features["creation_age"]


def test_more_accesses_produce_higher_access_frequency(extractor, now):
    low_access_memory = Memory(
        content="Low access memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now,
        updated_at=now,
        access_count=2,
    )

    high_access_memory = Memory(
        content="High access memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now,
        updated_at=now,
        access_count=10,
    )

    low_features = extractor.extract(
        low_access_memory,
        now=now,
        decay_rate=0.1,
    )

    high_features = extractor.extract(
        high_access_memory,
        now=now,
        decay_rate=0.1,
    )

    assert (
        high_features["access_frequency"]
        > low_features["access_frequency"]
    )


def test_features_are_bounded_between_zero_and_one(extractor, memory, now):
    features = extractor.extract(
        memory,
        now=now,
        decay_rate=0.1,
    )

    assert all(0.0 <= value <= 1.0 for value in features.values())


def test_rejects_invalid_memory_type(extractor, now):
    with pytest.raises(TypeError, match="memory must be a Memory instance"):
        extractor.extract(
            "invalid-memory",
            now=now,
            decay_rate=0.1,
        )


def test_rejects_naive_now(extractor, memory):
    naive_now = datetime(2026, 12, 20, 12, 0)

    with pytest.raises(ValueError, match="now must be timezone-aware"):
        extractor.extract(
            memory,
            now=naive_now,
            decay_rate=0.1,
        )


@pytest.mark.parametrize(
    "decay_rate",
    [None, "0.1", True],
)
def test_rejects_invalid_decay_rate_type(extractor, memory, now, decay_rate):
    with pytest.raises(TypeError, match="decay_rate must be numeric"):
        extractor.extract(
            memory,
            now=now,
            decay_rate=decay_rate,
        )


@pytest.mark.parametrize(
    "decay_rate",
    [-0.1, float("nan"), float("inf"), float("-inf")],
)
def test_rejects_invalid_decay_rate_value(extractor, memory, now, decay_rate):
    with pytest.raises(
        ValueError,
        match="decay_rate must be finite and non-negative",
    ):
        extractor.extract(
            memory,
            now=now,
            decay_rate=decay_rate,
        )


def test_rejects_now_before_creation_time(extractor, memory, now):
    earlier_now = memory.created_at - timedelta(days=1)

    with pytest.raises(
        ValueError,
        match="now cannot be earlier than memory creation time",
    ):
        extractor.extract(
            memory,
            now=earlier_now,
            decay_rate=0.1,
        )


def test_rejects_now_before_last_access_time(extractor, memory, now):
    earlier_now = memory.last_accessed_at - timedelta(hours=1)

    with pytest.raises(
        ValueError,
        match="now cannot be earlier than last access time",
    ):
        extractor.extract(
            memory,
            now=earlier_now,
            decay_rate=0.1,
        )


def test_zero_decay_rate_produces_zero_staleness(extractor, memory, now):
    features = extractor.extract(
        memory,
        now=now,
        decay_rate=0.0,
    )

    assert features["creation_age"] == 0.0
    assert features["last_access_age"] == 0.0
