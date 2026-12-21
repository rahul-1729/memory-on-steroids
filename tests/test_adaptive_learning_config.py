import pytest

from memory_on_steroids.adaptive.learner import AdaptiveLearningConfig


def test_default_configuration():
    config = AdaptiveLearningConfig()

    assert config.learning_rate == 0.01
    assert config.regularization == 0.001
    assert config.max_gradient_norm == 1.0
    assert config.min_samples == 5


def test_custom_valid_configuration():
    config = AdaptiveLearningConfig(
        learning_rate=0.05,
        regularization=0.01,
        max_gradient_norm=2.0,
        min_samples=10,
    )

    assert config.learning_rate == 0.05
    assert config.regularization == 0.01
    assert config.max_gradient_norm == 2.0
    assert config.min_samples == 10


@pytest.mark.parametrize(
    "learning_rate",
    [0, -0.01, float("nan"), float("inf"), float("-inf")],
)
def test_rejects_invalid_learning_rate(learning_rate):
    with pytest.raises(ValueError):
        AdaptiveLearningConfig(learning_rate=learning_rate)


@pytest.mark.parametrize(
    "regularization",
    [-0.01, float("nan"), float("inf"), float("-inf")],
)
def test_rejects_invalid_regularization(regularization):
    with pytest.raises(ValueError):
        AdaptiveLearningConfig(regularization=regularization)


def test_accepts_zero_regularization():
    config = AdaptiveLearningConfig(regularization=0.0)

    assert config.regularization == 0.0


@pytest.mark.parametrize(
    "max_gradient_norm",
    [0, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_rejects_invalid_max_gradient_norm(max_gradient_norm):
    with pytest.raises(ValueError):
        AdaptiveLearningConfig(max_gradient_norm=max_gradient_norm)


@pytest.mark.parametrize(
    "min_samples",
    [0, -1],
)
def test_rejects_invalid_min_samples(min_samples):
    with pytest.raises(ValueError):
        AdaptiveLearningConfig(min_samples=min_samples)


@pytest.mark.parametrize(
    "parameter",
    ["learning_rate", "regularization", "max_gradient_norm"],
)
def test_rejects_boolean_numeric_parameters(parameter):
    with pytest.raises(TypeError):
        AdaptiveLearningConfig(**{parameter: True})


@pytest.mark.parametrize(
    "parameter",
    ["learning_rate", "regularization", "max_gradient_norm"],
)
@pytest.mark.parametrize("value", ["invalid", None])
def test_rejects_non_numeric_parameters(parameter, value):
    with pytest.raises(TypeError):
        AdaptiveLearningConfig(**{parameter: value})


def test_rejects_boolean_min_samples():
    with pytest.raises(TypeError):
        AdaptiveLearningConfig(min_samples=True)


@pytest.mark.parametrize("value", [1.5, "5", None])
def test_rejects_non_integer_min_samples(value):
    with pytest.raises(TypeError):
        AdaptiveLearningConfig(min_samples=value)


def test_configuration_is_immutable():
    config = AdaptiveLearningConfig()

    with pytest.raises(AttributeError):
        config.learning_rate = 0.5
