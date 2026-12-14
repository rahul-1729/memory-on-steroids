from datetime import datetime

from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.base import LifecycleStrategy
from memory_on_steroids.lifecycle.strategies.exponential import ExponentialStrategy
from memory_on_steroids.lifecycle.strategies.hybrid import HybridStrategy
from memory_on_steroids.models.memory import Memory
from memory_on_steroids.types import MemoryType


class LifecycleEngine:
    """Orchestrates memory lifecycle scoring."""

    def __init__(self, config: MemoryConfig)-> None:
        self.config = config

        self.strategies: dict[str, LifecycleStrategy]={
            "exponential": ExponentialStrategy(),
            "hybrid": HybridStrategy()
        }

    def _get_strategy(self)->LifecycleStrategy:

        strategy_name = self.config.decay_strategy.value

        try:
            return self.strategies[strategy_name]
        except KeyError:
            raise NotImplementedError(
                f"Lifecycle strategy '{strategy_name}' is not implemented"
            ) from None

    def score(self, memory: Memory, *, now: datetime)->float:

        #Global switch: disable all decay.

        if not self.config.enable_decay:
            return 1.0

        #Validate the current timestamp
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        #Persistent memory types do not decay by default.
        persistent_types={
            MemoryType.SEMANTIC,
            MemoryType.PROCEDURAL
        }

        if (memory.memory_type in persistent_types and memory.decay_rate is None):
            return 1.0
        #Resolve the decay rate.
        decay_rate = (
            memory.decay_rate
            if memory.decay_rate is not  None
            else self.config.default_decay_rate
        )

        #Select the configured strategy.
        strategy = self._get_strategy()

        return strategy.score(
            memory,
            now=now,
            decay_rate=decay_rate
        )