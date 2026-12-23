
from datetime import UTC, datetime
from typing import Any

from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.models import Memory, MemoryQuery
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
    ) -> None:
        self.store = store
        self.ranker = ranker
        self.lifecycle_engine = lifecycle_engine
        self.rank_fusion = (
            rank_fusion if rank_fusion is not None else RankFusion()
        )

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

        relevance_ranking = None
        lifecycle_ranking = None

        # Generate relevance ranking.
        if self.ranker is not None:
            relevance_ranking = self.ranker.rank(
                query,
                filtered_memories,
            )

        # Generate lifecycle ranking using batch scoring.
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

        # Combine rankings when both are available.
        if relevance_ranking is not None and lifecycle_ranking is not None:
            filtered_memories = self.rank_fusion.combine(
                relevance_ranking,
                lifecycle_ranking,
            )
        elif relevance_ranking is not None:
            filtered_memories = relevance_ranking
        elif lifecycle_ranking is not None:
            filtered_memories = lifecycle_ranking

        # Apply pagination after ranking.
        filtered_memories = filtered_memories[offset:]

        if limit is not None:
            filtered_memories = filtered_memories[:limit]

        return filtered_memories
