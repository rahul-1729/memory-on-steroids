import math
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent
from memory_on_steroids.retrieval.base import MemoryRanker
from memory_on_steroids.retrieval.fusion import RankFusion
from memory_on_steroids.storage import MemoryStore
from memory_on_steroids.types import MemoryType


class RetrievalEngine:
    """Retrieve, filter, and rank memories."""

    def __init__(
        self,
        store: MemoryStore,
        ranker: MemoryRanker | None = None,
        lifecycle_engine: LifecycleEngine | None = None,
        rank_fusion: RankFusion | None = None,
        rankers: list[MemoryRanker] | None = None,
        ranking_weights: list[float] | None = None,
        event_emitter: EventEmitter | None = None,
    ) -> None:
        if not isinstance(store, MemoryStore):
            raise TypeError("store must be a MemoryStore instance")

        if ranker is not None and not isinstance(ranker, MemoryRanker):
            raise TypeError("ranker must be a MemoryRanker instance")

        if rankers is not None:
            if not isinstance(rankers, list):
                raise TypeError("rankers must be a list")

            if not all(isinstance(item, MemoryRanker) for item in rankers):
                raise TypeError(
                    "Every item in rankers must be a MemoryRanker instance"
                )

        if ranker is not None and rankers is not None:
            raise ValueError("Provide either ranker or rankers, not both")

        if rank_fusion is not None and not isinstance(rank_fusion, RankFusion):
            raise TypeError("rank_fusion must be a RankFusion instance")

        if ranking_weights is not None:
            if not isinstance(ranking_weights, list):
                raise TypeError("ranking_weights must be a list")

            expected_count = len(
                [ranker for ranker in ([ranker] if ranker is not None else rankers or [])]
            ) + (1 if lifecycle_engine is not None else 0)

            if len(ranking_weights) != expected_count:
                raise ValueError(
                    "ranking_weights must contain one weight for each ranking source"
                )

            for weight in ranking_weights:
                if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                    raise TypeError("Each ranking weight must be a number")

                if not math.isfinite(weight) or weight < 0:
                    raise ValueError(
                        "Each ranking weight must be finite and non-negative"
                    )

        if event_emitter is not None and not isinstance(event_emitter, EventEmitter):
            raise TypeError("event_emitter must be an EventEmitter instance")


        self.rankers = (
            [ranker]
            if ranker is not None
            else rankers if rankers is not None else []
        )

        self.store = store
        self.lifecycle_engine = lifecycle_engine
        self.rank_fusion = (
            rank_fusion if rank_fusion is not None else RankFusion()
        )
        self.ranking_weights = ranking_weights

        self.event_emitter=event_emitter

    def retrieve(
        self,
        query: str = "",
        memory_type: MemoryType | None = None,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
        *,
        now: datetime | None = None,
        agent_id: str | None = None,
    ) -> list[Memory]:
        """Retrieve memories using filters and optional ranking strategies."""

        start_time = perf_counter()

        if self.event_emitter is not None:
            self.event_emitter.emit(
                ObservabilityEvent(
                    name="retrieval.started",
                    component="retrieval",
                    metadata={"query_length": len(query)}
                )
            )
        memory_query = MemoryQuery(
            query=query,
            memory_type=memory_type,
            source=source,
            metadata=metadata,
            created_after=created_after,
            created_before=created_before,
            limit=None,
            offset=0,
        )

        filtered_memories = self.store.search(memory_query)

        if self.lifecycle_engine is not None:
            if now is None:
                now = datetime.now(UTC)

            if now.tzinfo is None or now.utcoffset() is None:
                raise ValueError("now must be timezone-aware")

        # Collect rankings from all configured ranking strategies.
        rankings: list[list[Memory]] = []

        for ranker in self.rankers:
            ranking = ranker.rank(query, filtered_memories)
            rankings.append(ranking)

        # Generate lifecycle ranking.
        if self.lifecycle_engine is not None:
            if hasattr(self.lifecycle_engine, "score_many"):
                lifecycle_scores = self.lifecycle_engine.score_many(
                    filtered_memories,
                    now=now,
                    agent_id=agent_id,
                )
            else:
                lifecycle_scores = {
                    memory.id: self.lifecycle_engine.score(
                        memory,
                        now=now,
                    )
                    for memory in filtered_memories
                }

            lifecycle_ranking = sorted(
                filtered_memories,
                key=lambda memory: lifecycle_scores[memory.id],
                reverse=True,
            )

            rankings.append(lifecycle_ranking)

        # Fuse all available rankings.
        if rankings:
            filtered_memories = self.rank_fusion.combine(
                rankings,
                weights=self.ranking_weights,
            )

        # Apply pagination after ranking and fusion.
        filtered_memories = filtered_memories[offset:]

        if limit is not None:
            filtered_memories = filtered_memories[:limit]

        duration_ms = (perf_counter()-start_time)*1000

        if self.event_emitter is not None:
            self.event_emitter.emit(
                ObservabilityEvent(
                    name="retrieval.completed",
                    component="retrieval",
                    metadata={
                        "duration_ms": duration_ms,
                        "result_count": len(filtered_memories)
                    },
                )
            )

        return filtered_memories
