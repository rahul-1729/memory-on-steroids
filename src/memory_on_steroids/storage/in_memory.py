from __future__ import annotations

from copy import deepcopy

from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage.base import MemoryStore


class InMemoryStore(MemoryStore):
    """Store memory records in a Python dictionary."""

    def __init__(self)->None:
        self._memories: dict[str, Memory]={}

    def add (self, memory: Memory)->None:
        if memory.id in self._memories:
            raise ValueError(f"Memory already exists: {memory.id}")

        self._memories[memory.id] = deepcopy(memory)

    def get(self, memory_id:str)->Memory | None:
        memory = self._memories.get(memory_id)
        return deepcopy(memory) if memory is not None else None

    def update(self, memory: Memory)->None:
        if memory.id not in self._memories:
            raise KeyError(f"Memory not found: {memory.id}")

        self._memories[memory.id] = deepcopy(memory)

    def delete(self, memory_id: str)->bool:
        return self._memories.pop(memory_id,None) is not None

    def list(self)->list[Memory]:
        return deepcopy(list(self._memories.values()))

    def search(self, query:MemoryQuery)-> list[Memory]:
        """Retrieve memories matching structured query filters"""

        memories=[
            memory
            for memory in self._memories.values()
            if(
                query.memory_type is None or memory.memory_type == query.memory_type
            )
            and (
                query.source is None or memory.source == query.source
            )
            and (
                query.metadata is None or all(
                    memory.metadata.get(key)==value
                    for key, value in query.metadata.items()
                )
            )
            and (
                query.created_after is None or memory.created_at>=query.created_after
            )
            and (
                query.created_before is None or memory.created_at <= query.created_before
            )
        ]


        return deepcopy(memories)