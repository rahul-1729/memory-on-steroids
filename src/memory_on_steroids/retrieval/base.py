from abc import ABC, abstractmethod

from memory_on_steroids.models import Memory


class MemoryRanker(ABC):
    """Abstract interface for ranking retrieved memories."""

    @abstractmethod
    def rank(self, query:str, memories:list[Memory])->list[Memory]:
        """Rank memories according to their relevance to a query."""
        raise NotImplementedError