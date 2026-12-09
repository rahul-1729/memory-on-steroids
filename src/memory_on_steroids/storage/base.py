from abc import ABC, abstractmethod

from memory_on_steroids.models import Memory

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