import math
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from memory_on_steroids.models.adaptive import (
    DEFAULT_ADAPTIVE_WEIGHTS,
    AdaptiveFeedback,
    AdaptiveModel,
)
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

def test_adaptive_model_creation():
    model = AdaptiveModel()

    assert model.weights == DEFAULT_ADAPTIVE_WEIGHTS
    assert model.bias == 0.0
    assert model.sample_count == 0
    assert model.version == 1
    assert model.updated_at.tzinfo is not None


def test_adaptive_model_uses_independent_weights():
    model_a = AdaptiveModel()
    model_b = AdaptiveModel()

    model_a.weights["creation_age"] = -0.8

    assert model_b.weights["creation_age"] == -0.4


def test_adaptive_model_accepts_custom_weights():
    weights = {
        "creation_age": -0.5,
        "last_access_age": -0.7,
        "importance": 0.8,
        "access_frequency": 0.3,
    }

    model = AdaptiveModel(weights=weights)

    assert model.weights == weights


@pytest.mark.parametrize(
    "weights",
    [
        None,
        [],
        "invalid",
    ],
)
def test_adaptive_model_rejects_invalid_weights_type(weights):
    with pytest.raises(TypeError, match="weights must be a dictionary"):
        AdaptiveModel(weights=weights)


def test_adaptive_model_rejects_missing_feature():
    weights = DEFAULT_ADAPTIVE_WEIGHTS.copy()
    weights.pop("creation_age")

    with pytest.raises(ValueError, match="exactly the expected features"):
        AdaptiveModel(weights=weights)


def test_adaptive_model_rejects_unknown_feature():
    weights = DEFAULT_ADAPTIVE_WEIGHTS.copy()
    weights["unknown_feature"] = 0.5

    with pytest.raises(ValueError, match="exactly the expected features"):
        AdaptiveModel(weights=weights)


@pytest.mark.parametrize("weight", [True, False, "0.5", None])
def test_adaptive_model_rejects_invalid_weight_type(weight):
    weights = DEFAULT_ADAPTIVE_WEIGHTS.copy()
    weights["creation_age"] = weight

    with pytest.raises(TypeError, match="weight for creation_age must be a numeric"):
        AdaptiveModel(weights=weights)


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -float("inf")])
def test_adaptive_model_rejects_non_finite_weight(weight):
    weights = DEFAULT_ADAPTIVE_WEIGHTS.copy()
    weights["creation_age"] = weight

    with pytest.raises(ValueError, match="weight for creation_age must be finite"):
        AdaptiveModel(weights=weights)


def test_adaptive_model_rejects_invalid_bias_type():
    with pytest.raises(TypeError, match="bias must be numeric"):
        AdaptiveModel(bias=True)


@pytest.mark.parametrize("bias", [float("nan"), float("inf"), -float("inf")])
def test_adaptive_model_rejects_non_finite_bias(bias):
    with pytest.raises(ValueError, match="bias must be finite"):
        AdaptiveModel(bias=bias)


def test_adaptive_model_rejects_invalid_sample_count_type():
    with pytest.raises(TypeError, match="sample_count must be an integer"):
        AdaptiveModel(sample_count=True)


def test_adaptive_model_rejects_negative_sample_count():
    with pytest.raises(ValueError, match="sample_count cannot be negative"):
        AdaptiveModel(sample_count=-1)


def test_adaptive_model_rejects_invalid_version_type():
    with pytest.raises(TypeError, match="version must be an integer"):
        AdaptiveModel(version=True)


def test_adaptive_model_rejects_non_positive_version():
    with pytest.raises(ValueError, match="version must be positive"):
        AdaptiveModel(version=0)


def test_adaptive_model_accepts_custom_updated_at():
    timestamp = datetime.now(UTC)

    model = AdaptiveModel(updated_at=timestamp)

    assert model.updated_at == timestamp


def test_adaptive_model_rejects_invalid_updated_at_type():
    with pytest.raises(TypeError, match="updated_at must be a datetime"):
        AdaptiveModel(updated_at="2026-12-18")


def test_adaptive_model_rejects_naive_updated_at():
    timestamp = datetime(2026, 12, 18)

    with pytest.raises(ValueError, match="updated_at must be timezone-aware"):
        AdaptiveModel(updated_at=timestamp)

