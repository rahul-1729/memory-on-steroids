import math
from dataclasses import dataclass

from memory_on_steroids.types import DecayStrategy


@dataclass(frozen=True)
class MemoryConfig:
    """Configuration for memory lifecycle behavior."""

    decay_strategy: DecayStrategy = DecayStrategy.HYBRID
    default_decay_rate: float =0.1
    enable_decay: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.decay_strategy,DecayStrategy):
            raise TypeError("decay_strategy must be a valid DecayStrategy")

        if isinstance(self.default_decay_rate,bool) or not isinstance(self.default_decay_rate,(int,float)):
            raise TypeError("default_decay_rate must be numeric")

        if not math.isfinite(self.default_decay_rate):
            raise ValueError("default_decay_rate cannot be infinite or nan.")

        if self.default_decay_rate < 0:
            raise ValueError("default_decay_rate cannot be negative.")

        if not isinstance(self.enable_decay, bool):
            raise TypeError("enable_decay must be a boolean.")