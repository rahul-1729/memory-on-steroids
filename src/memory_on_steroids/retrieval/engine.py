from datetime import datetime
from typing import Any

from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage import MemoryStore
from memory_on_steroids.types import MemoryType

from memory_on_steroids.retrieval.base import MemoryRanker

class RetrievalEngine:
    """Retrieve, filter, and rank memories."""

    def __init__(
            self,
            store: MemoryStore,
            ranker: MemoryRanker | None = None
    ) -> None:
        self.store = store
        self.ranker = ranker

    def retrieve(
            self,
            query: str ="",
            memory_type: MemoryType | None=None,
            source: str | None=None,
            metadata: dict[str,Any] | None = None,
            created_after: datetime | None=None,
            created_before: datetime | None = None,
            limit: int | None = None,
            offset: int =0,


    ) -> list[Memory]:
        """Retrieve memories using filters and an optional ranking strategy."""

       

        memory_query = MemoryQuery(
            query=query,
            memory_type=memory_type,
            source=source,
            metadata=metadata,
            created_after=created_after,
            created_before = created_before,
            limit=None,
            offset =0
        )

        filtered_memories = self.store.search(memory_query)

        
        if self.ranker is not None:
             filtered_memories = self.ranker.rank(
                  query,
                  filtered_memories,
             )

        filtered_memories = filtered_memories[offset:]

        if limit is not None:
             filtered_memories = filtered_memories[:limit]

        return filtered_memories

             

    


