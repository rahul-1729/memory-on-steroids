from datetime import datetime
from time import perf_counter
from typing import ClassVar

from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.base import LifecycleStrategy
from memory_on_steroids.lifecycle.strategies.exponential import ExponentialStrategy
from memory_on_steroids.lifecycle.strategies.hybrid import HybridStrategy
from memory_on_steroids.models.memory import Memory
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent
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
        event_emitter: EventEmitter | None = None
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

        if event_emitter is not None and not isinstance(event_emitter, EventEmitter):
            raise TypeError("event_emitter must be an EventEmitter")

        self.event_emitter = event_emitter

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
        
        start_time = perf_counter()
        if self.event_emitter is not None:
            self.event_emitter.emit(
                ObservabilityEvent(
                    name="lifecycle.scoring.started",
                    component="lifecycle",
                    metadata={
                        "memory_id": memory.id,
                        "memory_type": memory.memory_type.value
                    }
                )
            )

        if not self.config.enable_decay:
            score = 1.0
            self._emit_scoring_completed(memory,score,start_time)
            return score

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        if (
            memory.memory_type in self.PERSISTENT_TYPES
            and memory.decay_rate is None
        ):
            score = 1.0
            self._emit_scoring_completed(memory,score,start_time)
            return score

        decay_rate = (
            memory.decay_rate
            if memory.decay_rate is not None
            else self.config.default_decay_rate
        )

        strategy = self._get_strategy()

        if isinstance(strategy, AdaptiveStrategy):
            self._validate_agent_id(agent_id)
            
            score = strategy.score(
                memory,
                now=now,
                decay_rate=decay_rate,
                agent_id=agent_id,
            )

            self._emit_scoring_completed(memory, score, start_time)
            return score

        score = strategy.score(
            memory,
            now=now,
            decay_rate=decay_rate,
        )

        self._emit_scoring_completed(memory, score, start_time)
        return score

    def _emit_scoring_completed(
        self,
        memory: Memory,
        score: float,
        start_time: float,
    ) -> None:
        if self.event_emitter is None:
            return

        self.event_emitter.emit(
            ObservabilityEvent(
                name="lifecycle.scoring.completed",
                component="lifecycle",
                metadata={
                    "memory_id": memory.id,
                    "score": score,
                    "duration_ms": (perf_counter() - start_time) * 1000,
                },
            )
        )

    def _emit_batch_scoring_completed(
        self,
        memory_count: int,
        scores: dict[str, float],
        start_time: float,
    ) -> None:
        if self.event_emitter is None:
            return

        self.event_emitter.emit(
            ObservabilityEvent(
                name="lifecycle.batch_scoring.completed",
                component="lifecycle",
                metadata={
                    "memory_count": memory_count,
                    "scored_count": len(scores),
                    "duration_ms": (perf_counter() - start_time) * 1000,
                },
            )
        )

    def score_many(
        self,
        memories: list[Memory],
        *,
        now: datetime,
        agent_id: str | None = None,
    ) -> dict[str, float]:
        start_time=perf_counter()

        if self.event_emitter is not None:
            self.event_emitter.emit(
                ObservabilityEvent(
                    name="lifecycle.batch_scoring.started",
                    component="lifecycle",
                    metadata={
                        "memory_count": len(memories)
                    }
                )
            )
        if not self.config.enable_decay:
            scores = {memory.id: 1.0 for memory in memories}
            self._emit_batch_scoring_completed(
                len(memories), scores, start_time
            )
            return scores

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
            self._emit_batch_scoring_completed(len(memories), scores, start_time)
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
            self._emit_batch_scoring_completed(
                            len(memories), scores, start_time
                        )
            return scores

        for memory in eligible_memories:
            scores[memory.id] = self.score(
                memory,
                now=now,
            )

        self._emit_batch_scoring_completed(len(memories), scores, start_time)
        return scores
