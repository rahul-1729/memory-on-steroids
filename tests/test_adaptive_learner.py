
import math
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from memory_on_steroids.adaptive.learner import (
    AdaptiveLearner,
    AdaptiveLearningConfig,
)
from memory_on_steroids.models import AdaptiveFeedback, AdaptiveModel
from memory_on_steroids.types import FeedbackSource


@pytest.fixture
def model():
    return AdaptiveModel(
        weights={
            "creation_age": -0.4,
            "last_access_age": -0.6,
            "importance": 0.6,
            "access_frequency": 0.4,
        },
        bias=0.1,
    )


@pytest.fixture
def features():
    return {
        "creation_age": 0.2,
        "last_access_age": 0.3,
        "importance": 0.8,
        "access_frequency": 0.5,
    }


@pytest.fixture
def feedback():
    return AdaptiveFeedback(
        memory_id=uuid4(),
        usefulness=0.7,
        confidence=0.8,
        source=FeedbackSource.EXPLICIT_USER,
        created_at=datetime.now(UTC),
    )


@pytest.fixture
def learner():
    return AdaptiveLearner()


def test_predict_returns_probability_between_zero_and_one(
    learner, model, features
):
    prediction = learner.predict(model, features)

    assert 0.0 <= prediction <= 1.0


def test_predict_uses_all_model_weights(learner, model, features):
    weighted_sum = (
        model.bias
        + model.weights["creation_age"] * features["creation_age"]
        + model.weights["last_access_age"] * features["last_access_age"]
        + model.weights["importance"] * features["importance"]
        + model.weights["access_frequency"] * features["access_frequency"]
    )

    expected = 1.0 / (1.0 + math.exp(-weighted_sum))

    assert learner.predict(model, features) == pytest.approx(expected)


def test_predict_accounts_for_bias(learner, model, features):
    prediction_with_bias = learner.predict(model, features)

    model_without_bias = AdaptiveModel(
        weights=model.weights.copy(),
        bias=0.0,
    )
    prediction_without_bias = learner.predict(model_without_bias, features)

    assert prediction_with_bias > prediction_without_bias


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, 0.5),
        (1000.0, 1.0),
        (-1000.0, 0.0),
    ],
)
def test_sigmoid_is_numerically_stable(value, expected):
    result = AdaptiveLearner._sigmoid(value)

    assert result == pytest.approx(expected)


def test_calculate_gradients_returns_expected_values(
    learner, model, features, feedback
):
    weight_gradients, bias_gradient = learner.calculate_gradients(
        model, features, feedback
    )

    prediction = learner.predict(model, features)
    error = prediction - feedback.usefulness

    for feature_name, feature_value in features.items():
        expected = (
            feedback.confidence * error * feature_value
            + learner.config.regularization * model.weights[feature_name]
        )
        assert weight_gradients[feature_name] == pytest.approx(expected)

    assert bias_gradient == pytest.approx(feedback.confidence * error)


def test_higher_confidence_scales_data_gradients(model, features):
    config = AdaptiveLearningConfig(regularization=0.0)
    learner = AdaptiveLearner(config)

    low_confidence_feedback = AdaptiveFeedback(
        memory_id=uuid4(),
        usefulness=0.7,
        confidence=0.2,
        source=FeedbackSource.EXPLICIT_USER,
        created_at=datetime.now(UTC),
    )

    high_confidence_feedback = AdaptiveFeedback(
        memory_id=uuid4(),
        usefulness=0.7,
        confidence=0.8,
        source=FeedbackSource.EXPLICIT_USER,
        created_at=datetime.now(UTC),
    )

    low_weights, low_bias = learner.calculate_gradients(
        model, features, low_confidence_feedback
    )
    high_weights, high_bias = learner.calculate_gradients(
        model, features, high_confidence_feedback
    )

    for feature_name in features:
        assert high_weights[feature_name] == pytest.approx(
            low_weights[feature_name] * 4
        )

    assert high_bias == pytest.approx(low_bias * 4)


def test_l2_regularization_affects_weight_gradients_only(model, features):
    config_without_regularization = AdaptiveLearningConfig(
        regularization=0.0
    )
    config_with_regularization = AdaptiveLearningConfig(
        regularization=0.5
    )

    learner_without = AdaptiveLearner(config_without_regularization)
    learner_with = AdaptiveLearner(config_with_regularization)

    feedback = AdaptiveFeedback(
        memory_id=uuid4(),
        usefulness=0.7,
        confidence=0.8,
        source=FeedbackSource.EXPLICIT_USER,
        created_at=datetime.now(UTC),
    )

    gradients_without, bias_without = learner_without.calculate_gradients(
        model, features, feedback
    )
    gradients_with, bias_with = learner_with.calculate_gradients(
        model, features, feedback
    )

    for feature_name in features:
        expected_difference = (
            config_with_regularization.regularization
            * model.weights[feature_name]
        )

        assert gradients_with[feature_name] - gradients_without[feature_name] == (
            pytest.approx(expected_difference)
        )

    assert bias_with == pytest.approx(bias_without)


def test_prediction_does_not_mutate_model(learner, model, features):
    original_weights = model.weights.copy()
    original_bias = model.bias

    learner.predict(model, features)

    assert model.weights == original_weights
    assert model.bias == original_bias


def test_update_changes_model_weights(learner, model, features, feedback):
    updated_model = learner.update(model, features, feedback)

    assert updated_model.weights != model.weights


def test_update_changes_bias(learner, model, features, feedback):
    updated_model = learner.update(model, features, feedback)

    assert updated_model.bias != model.bias


def test_update_increments_sample_count(learner, model, features, feedback):
    updated_model = learner.update(model, features, feedback)

    assert updated_model.sample_count == model.sample_count + 1


def test_update_refreshes_timestamp(learner, model, features, feedback):
    updated_model = learner.update(model, features, feedback)

    assert updated_model.updated_at >= model.updated_at


def test_update_does_not_mutate_original_model(
    learner, model, features, feedback
):
    original_weights = model.weights.copy()
    original_bias = model.bias
    original_sample_count = model.sample_count

    learner.update(model, features, feedback)

    assert model.weights == original_weights
    assert model.bias == original_bias
    assert model.sample_count == original_sample_count


def test_update_preserves_model_version(learner, model, features, feedback):
    updated_model = learner.update(model, features, feedback)

    assert updated_model.version == model.version


def test_update_without_gradient_clipping(model, features, feedback):
    config = AdaptiveLearningConfig(max_gradient_norm=100.0)
    learner = AdaptiveLearner(config)

    weight_gradients, bias_gradient = learner.calculate_gradients(
        model, features, feedback
    )

    updated_model = learner.update(model, features, feedback)

    for name, gradient in weight_gradients.items():
        expected = model.weights[name] - config.learning_rate * gradient
        assert updated_model.weights[name] == pytest.approx(expected)

    expected_bias = model.bias - config.learning_rate * bias_gradient
    assert updated_model.bias == pytest.approx(expected_bias)


def test_update_applies_gradient_clipping(model, features, feedback):
    config = AdaptiveLearningConfig(
        learning_rate=0.01,
        regularization=0.001,
        max_gradient_norm=0.0001,
    )
    learner = AdaptiveLearner(config)

    weight_gradients, bias_gradient = learner.calculate_gradients(
        model, features, feedback
    )

    gradient_norm = math.sqrt(
        sum(gradient**2 for gradient in weight_gradients.values())
        + bias_gradient**2
    )

    assert gradient_norm > config.max_gradient_norm

    clipping_factor = config.max_gradient_norm / gradient_norm

    expected_weights = {
        name: model.weights[name]
        - config.learning_rate * gradient * clipping_factor
        for name, gradient in weight_gradients.items()
    }

    expected_bias = (
        model.bias
        - config.learning_rate * bias_gradient * clipping_factor
    )

    updated_model = learner.update(model, features, feedback)

    for name, expected in expected_weights.items():
        assert updated_model.weights[name] == pytest.approx(expected)

    assert updated_model.bias == pytest.approx(expected_bias)


def test_zero_confidence_with_zero_regularization_does_not_change_parameters(
    model, features, feedback
):
    config = AdaptiveLearningConfig(regularization=0.0)
    learner = AdaptiveLearner(config)

    feedback.confidence = 0.0

    updated_model = learner.update(model, features, feedback)

    assert updated_model.weights == model.weights
    assert updated_model.bias == model.bias
    assert updated_model.sample_count == model.sample_count + 1

