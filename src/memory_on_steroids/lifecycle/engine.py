from datetime import datetime
from typing import ClassVar

from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.base import LifecycleStrategy
from memory_on_steroids.lifecycle.strategies.exponential import ExponentialStrategy
from memory_on_steroids.lifecycle.strategies.hybrid import HybridStrategy
from memory_on_steroids.models.memory import Memory
from memory_on_steroids.types import MemoryType


class LifecycleEngine:
    """Orchestrates memory lifecycle scoring."""

    PERSISTENT_TYPES: ClassVar[set[MemoryType]]  = {
        MemoryType.SEMANTIC,
        MemoryType.PROCEDURAL,
    }

    def __init__(
        self,
        config: MemoryConfig,
        adaptive_strategy: AdaptiveStrategy | None = None,
    ) -> None:
        if adaptive_strategy is not None and not isinstance(
            adaptive_strategy, AdaptiveStrategy
        ):
            raise TypeError("adaptive_strategy must be an AdaptiveStrategy")

        self.config = config

        self.strategies: dict[str, LifecycleStrategy] = {
            "exponential": ExponentialStrategy(),
            "hybrid": HybridStrategy(),
        }

        if adaptive_strategy is not None:
            self.strategies["adaptive"] = adaptive_strategy

    def _get_strategy(self) -> LifecycleStrategy:
        strategy_name = self.config.decay_strategy.value

        try:
            return self.strategies[strategy_name]
        except KeyError:
            raise NotImplementedError(
                f"Lifecycle strategy '{strategy_name}' is not implemented"
            ) from None

    @staticmethod
    def _validate_agent_id(agent_id: str | None) -> None:
        if not isinstance(agent_id, str):
            raise TypeError("agent_id must be a string")

        if not agent_id.strip():
            raise ValueError("agent_id cannot be empty")

    def score(
        self,
        memory: Memory,
        *,
        now: datetime,
        agent_id: str | None = None,
    ) -> float:
        if not self.config.enable_decay:
            return 1.0

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        if (
            memory.memory_type in self.PERSISTENT_TYPES
            and memory.decay_rate is None
        ):
            return 1.0

        decay_rate = (
            memory.decay_rate
            if memory.decay_rate is not None
            else self.config.default_decay_rate
        )

        strategy = self._get_strategy()

        if isinstance(strategy, AdaptiveStrategy):
            self._validate_agent_id(agent_id)

            return strategy.score(
                memory,
                now=now,
                decay_rate=decay_rate,
                agent_id=agent_id,
            )

        return strategy.score(
            memory,
            now=now,
            decay_rate=decay_rate,
        )

    def score_many(
        self,
        memories: list[Memory],
        *,
        now: datetime,
        agent_id: str | None = None,
    ) -> dict[str, float]:
        if not self.config.enable_decay:
            return {memory.id: 1.0 for memory in memories}

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        strategy = self._get_strategy()

        scores: dict[str, float] = {}
        eligible_memories: list[Memory] = []

        # Preserve the persistent-memory policy.
        for memory in memories:
            if (
                memory.memory_type in self.PERSISTENT_TYPES
                and memory.decay_rate is None
            ):
                scores[memory.id] = 1.0
            else:
                eligible_memories.append(memory)

        if not eligible_memories:
            return scores

        if isinstance(strategy, AdaptiveStrategy):
            self._validate_agent_id(agent_id)

            adaptive_scores = strategy.score_many(
                eligible_memories,
                now=now,
                default_decay_rate=self.config.default_decay_rate,
                agent_id=agent_id,
            )

            scores.update(adaptive_scores)
            return scores

        for memory in eligible_memories:
            scores[memory.id] = self.score(
                memory,
                now=now,
            )

        return scores
