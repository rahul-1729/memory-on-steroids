
import math
from dataclasses import dataclass
from datetime import UTC, datetime

from memory_on_steroids.models import AdaptiveFeedback, AdaptiveModel


@dataclass(frozen=True)
class AdaptiveLearningConfig:
    """Configuration for online adaptive learning."""

    learning_rate: float = 0.01
    regularization: float = 0.001
    max_gradient_norm: float = 1.0
    min_samples: int = 5

    def __post_init__(self) -> None:
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
        ):
            raise TypeError("learning_rate must be numeric")

        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")

        if (
            isinstance(self.regularization, bool)
            or not isinstance(self.regularization, (int, float))
        ):
            raise TypeError("regularization must be numeric")

        if (
            not math.isfinite(self.regularization)
            or self.regularization < 0
        ):
            raise ValueError("regularization must be finite and non-negative")

        if (
            isinstance(self.max_gradient_norm, bool)
            or not isinstance(self.max_gradient_norm, (int, float))
        ):
            raise TypeError("max_gradient_norm must be numeric")

        if (
            not math.isfinite(self.max_gradient_norm)
            or self.max_gradient_norm <= 0
        ):
            raise ValueError("max_gradient_norm must be finite and positive")

        if isinstance(self.min_samples, bool) or not isinstance(
            self.min_samples, int
        ):
            raise TypeError("min_samples must be an integer")

        if self.min_samples < 1:
            raise ValueError("min_samples must be at least 1")


class AdaptiveLearner:
    """Learn memory usefulness from feedback using online logistic regression."""

    def __init__(
        self,
        config: AdaptiveLearningConfig | None = None,
    ) -> None:
        self.config = config or AdaptiveLearningConfig()

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))

        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def predict(
        self,
        model: AdaptiveModel,
        features: dict[str, float],
    ) -> float:
        weighted_sum = model.bias

        for feature_name, feature_value in features.items():
            weighted_sum += model.weights[feature_name] * feature_value

        return self._sigmoid(weighted_sum)

    def calculate_gradients(
        self,
        model: AdaptiveModel,
        features: dict[str, float],
        feedback: AdaptiveFeedback,
    ) -> tuple[dict[str, float], float]:
        prediction = self.predict(model, features)
        error = prediction - feedback.usefulness

        weight_gradients = {
            feature_name: (
                feedback.confidence * error * feature_value
                + self.config.regularization * model.weights[feature_name]
            )
            for feature_name, feature_value in features.items()
        }

        bias_gradient = feedback.confidence * error

        return weight_gradients, bias_gradient

    def update(
        self,
        model: AdaptiveModel,
        features: dict[str, float],
        feedback: AdaptiveFeedback,
    ) -> AdaptiveModel:
        weight_gradients, bias_gradient = self.calculate_gradients(
            model,
            features,
            feedback,
        )

        gradient_norm = math.sqrt(
            sum(gradient**2 for gradient in weight_gradients.values())
            + bias_gradient**2
        )

        if gradient_norm > self.config.max_gradient_norm:
            clipping_factor = self.config.max_gradient_norm / gradient_norm

            weight_gradients = {
                name: gradient * clipping_factor
                for name, gradient in weight_gradients.items()
            }

            bias_gradient *= clipping_factor

        updated_weights = {
            name: model.weights[name]
            - self.config.learning_rate * gradient
            for name, gradient in weight_gradients.items()
        }

        return AdaptiveModel(
            weights=updated_weights,
            bias=model.bias - self.config.learning_rate * bias_gradient,
            sample_count=model.sample_count + 1,
            version=model.version,
            updated_at=datetime.now(UTC),
        )
