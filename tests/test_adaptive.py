import math
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from memory_on_steroids.models.adaptive import AdaptiveFeedback
from memory_on_steroids.types.feedback_source import FeedbackSource


@pytest.fixture
def valid_feedback_data():
    return{
        "memory_id": uuid4(),
        "usefulness":0.8,
        "confidence":0.9,
        "source":FeedbackSource.  EXPLICIT_USER,
        "created_at": datetime.now(UTC)
    }

def test_adaptive_feedback_creation(valid_feedback_data):
    feedback = AdaptiveFeedback(**valid_feedback_data)

    assert feedback.memory_id == valid_feedback_data["memory_id"]
    assert feedback.usefulness==0.8
    assert feedback.confidence ==0.9
    assert feedback.source == FeedbackSource.EXPLICIT_USER
    assert feedback.retrieval_id is None
    assert feedback.created_at == valid_feedback_data["created_at"]

@pytest.mark.parametrize("usefulness", [0.0, 0.5, 1.0])
def test_adaptive_feedback_accepts_valid_usefulness(
    valid_feedback_data, usefulness
):
    valid_feedback_data["usefulness"] = usefulness

    feedback = AdaptiveFeedback(**valid_feedback_data)

    assert feedback.usefulness == usefulness


@pytest.mark.parametrize("usefulness", [-0.1, 1.1])
def test_adaptive_feedback_rejects_out_of_range_usefulness(
    valid_feedback_data, usefulness
):
    valid_feedback_data["usefulness"] = usefulness

    with pytest.raises(ValueError, match="usefulness must be between"):
        AdaptiveFeedback(**valid_feedback_data)


@pytest.mark.parametrize("usefulness", [True, False, "0.5", None])
def test_adaptive_feedback_rejects_invalid_usefulness_type(
    valid_feedback_data, usefulness
):
    valid_feedback_data["usefulness"] = usefulness

    with pytest.raises(TypeError, match="usefulness must be numeric"):
        AdaptiveFeedback(**valid_feedback_data)


@pytest.mark.parametrize("usefulness", [math.nan, math.inf, -math.inf])
def test_adaptive_feedback_rejects_non_finite_usefulness(
    valid_feedback_data, usefulness
):
    valid_feedback_data["usefulness"] = usefulness

    with pytest.raises(ValueError, match="usefulness must be finite"):
        AdaptiveFeedback(**valid_feedback_data)


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_adaptive_feedback_accepts_valid_confidence(
    valid_feedback_data, confidence
):
    valid_feedback_data["confidence"] = confidence

    feedback = AdaptiveFeedback(**valid_feedback_data)

    assert feedback.confidence == confidence


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_adaptive_feedback_rejects_out_of_range_confidence(
    valid_feedback_data, confidence
):
    valid_feedback_data["confidence"] = confidence

    with pytest.raises(ValueError, match="confidence must be between"):
        AdaptiveFeedback(**valid_feedback_data)


@pytest.mark.parametrize("confidence", [True, False, "0.5", None])
def test_adaptive_feedback_rejects_invalid_confidence_type(
    valid_feedback_data, confidence
):
    valid_feedback_data["confidence"] = confidence

    with pytest.raises(TypeError, match="confidence must be numeric"):
        AdaptiveFeedback(**valid_feedback_data)


@pytest.mark.parametrize("confidence", [math.nan, math.inf, -math.inf])
def test_adaptive_feedback_rejects_non_finite_confidence(
    valid_feedback_data, confidence
):
    valid_feedback_data["confidence"] = confidence

    with pytest.raises(ValueError, match="confidence must be finite"):
        AdaptiveFeedback(**valid_feedback_data)


def test_adaptive_feedback_rejects_invalid_memory_id(valid_feedback_data):
    valid_feedback_data["memory_id"] = "not-a-uuid"

    with pytest.raises(TypeError, match="memory_id must be a UUID"):
        AdaptiveFeedback(**valid_feedback_data)


def test_adaptive_feedback_rejects_invalid_source(valid_feedback_data):
    valid_feedback_data["source"] = "explicit_user"

    with pytest.raises(TypeError, match="source must be a valid FeedbackSource"):
        AdaptiveFeedback(**valid_feedback_data)


def test_adaptive_feedback_accepts_retrieval_id(valid_feedback_data):
    retrieval_id = uuid4()
    valid_feedback_data["retrieval_id"] = retrieval_id

    feedback = AdaptiveFeedback(**valid_feedback_data)

    assert feedback.retrieval_id == retrieval_id


def test_adaptive_feedback_rejects_invalid_retrieval_id(valid_feedback_data):
    valid_feedback_data["retrieval_id"] = "not-a-uuid"

    with pytest.raises(TypeError, match="retrieval_id must be a UUID or None"):
        AdaptiveFeedback(**valid_feedback_data)


def test_adaptive_feedback_rejects_invalid_created_at_type(valid_feedback_data):
    valid_feedback_data["created_at"] = "2026-12-18"

    with pytest.raises(TypeError, match="created_at must be a datetime"):
        AdaptiveFeedback(**valid_feedback_data)


def test_adaptive_feedback_rejects_naive_datetime(valid_feedback_data):
    valid_feedback_data["created_at"] = datetime(2026, 12, 18)

    with pytest.raises(ValueError, match="created_at must be timezone-aware"):
        AdaptiveFeedback(**valid_feedback_data)


def test_adaptive_feedback_rejects_datetime_without_utc_offset(valid_feedback_data):
    valid_feedback_data["created_at"] = datetime(
        2026, 12, 18, tzinfo=None
    )

    with pytest.raises(ValueError, match="created_at must be timezone-aware"):
        AdaptiveFeedback(**valid_feedback_data)
