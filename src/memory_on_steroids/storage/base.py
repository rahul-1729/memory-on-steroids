from __future__ import annotations

from abc import ABC, abstractmethod

from memory_on_steroids.models import Memory, MemoryQuery


class MemoryStore(ABC):
    """Abstract interface for memory storage backends."""

    @abstractmethod
    def add(self, memory: Memory)->None:
        """Store a new memory record."""
        raise NotImplementedError

    @abstractmethod
    def get(self, memory_id: str)->Memory | None:
        """Retrieve a memory by its ID."""
        raise NotImplementedError

    @abstractmethod
    def update(self, memory:Memory)->None:
        """Update an existing memory record."""
        raise NotImplementedError

    @abstractmethod
    def delete(self,memory_id:str)->bool:
        """Delete a memory by its ID."""
        raise NotImplementedError

    @abstractmethod
    def list(self)->list[Memory]:
        """Return all stored memory records"""
        raise NotImplementedError

    @abstractmethod
    def search (self, query: MemoryQuery)-> list[Memory]:
        """
        Retrieve memories matching structured query filters.

        Storage backends should apply supported structured filters efficiently. Query text is reserved for retrieval and ranking strategies, not interpreted as a storage-level text search. Final ranking and pagination and handled by RetrievalEngine.
        """

        raise NotImplementedError