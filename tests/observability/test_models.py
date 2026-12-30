
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from memory_on_steroids.observability.models import ObservabilityEvent


def test_event_accepts_valid_configuration():
    event = ObservabilityEvent(
        name="retrieval.completed",
        component="retrieval",
        metadata={"result_count": 5},
    )

    assert event.name == "retrieval.completed"
    assert event.component == "retrieval"
    assert event.metadata == {"result_count": 5}


def test_event_uses_utc_timestamp_by_default():
    event = ObservabilityEvent(name="retrieval.completed")

    assert event.timestamp.tzinfo == UTC


def test_event_accepts_custom_timestamp():
    timestamp = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)

    event = ObservabilityEvent(
        name="retrieval.completed",
        timestamp=timestamp,
    )

    assert event.timestamp == timestamp


def test_event_rejects_non_string_name():
    with pytest.raises(TypeError, match="name"):
        ObservabilityEvent(name=123)


@pytest.mark.parametrize("name", ["", " ", "   "])
def test_event_rejects_empty_name(name):
    with pytest.raises(ValueError, match="name"):
        ObservabilityEvent(name=name)


def test_event_rejects_invalid_timestamp_type():
    with pytest.raises(TypeError, match="timestamp"):
        ObservabilityEvent(
            name="retrieval.completed",
            timestamp="2026-12-30",
        )


def test_event_rejects_naive_timestamp():
    timestamp = datetime(2026, 12, 30, 12, 0)

    with pytest.raises(ValueError, match="timezone-aware"):
        ObservabilityEvent(
            name="retrieval.completed",
            timestamp=timestamp,
        )


def test_event_rejects_non_string_component():
    with pytest.raises(TypeError, match="component"):
        ObservabilityEvent(
            name="retrieval.completed",
            component=123,
        )


def test_event_rejects_non_dictionary_metadata():
    with pytest.raises(TypeError, match="metadata"):
        ObservabilityEvent(
            name="retrieval.completed",
            metadata=["invalid"],
        )


def test_event_is_frozen():
    event = ObservabilityEvent(name="retrieval.completed")

    with pytest.raises(FrozenInstanceError):
        event.name = "retrieval.failed"


def test_event_copies_metadata():
    original_metadata = {"result_count": 5}

    event = ObservabilityEvent(
        name="retrieval.completed",
        metadata=original_metadata,
    )

    original_metadata["result_count"] = 10

    assert event.metadata["result_count"] == 5
