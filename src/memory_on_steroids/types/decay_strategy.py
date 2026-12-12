from enum import StrEnum


class DecayStrategy(StrEnum):
    """Available strategies for calculating memory decay."""

    EXPONENTIAL = "exponential"
    HYBRID = "hybrid"
    ADAPTIVE = "adaptive"