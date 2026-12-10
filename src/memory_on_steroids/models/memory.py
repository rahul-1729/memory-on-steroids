from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from memory_on_steroids.types.memory_type import MemoryType


class _UnsetType:
    pass

_UNSET = _UnsetType()

@dataclass
class Memory:
    """Represents a single memory record"""

    content: str
    memory_type: MemoryType

    id: str = field(default_factory=lambda: str(uuid4()))

    created_at: datetime = field(default_factory=lambda:datetime.now(UTC))

    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    metadata: dict[str, Any] = field(default_factory=dict)

    source: str | None = None

    def __post_init__(self)-> None:
        if not self.content or not self.content.strip():
            raise ValueError("Memory content cannot be empty.")

        if not isinstance(self.memory_type, MemoryType):
            raise TypeError("memory_type must be a MemoryType")

        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware.")
        
        if self.updated_at.tzinfo is None or self.updated_at.utcoffset() is None:
            raise ValueError("updated_at must be timezone-aware.")

        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be earlier than created at")


    def update(
            self,
            content: str| None = None,
            metadata: Mapping[str,Any] | None=None,
            source: str | None | _UnsetType = _UNSET
    )-> None:
        """Update mutable memory fields and refresh the update timestamp."""

        if content is not None:
            if not isinstance(content,str):
                raise TypeError("content must be a string")
            if not content.strip():
                raise ValueError("Memory content cannot be empty")
            

        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise TypeError("metadata must be a mapping")
            new_metadata = dict(metadata)
        else:
            new_metadata=None


        if source is not _UNSET and source is not None and not isinstance(source,str):
            raise TypeError("source must be a string or None")
            
           

        if content is not None:
            self.content = content

        if new_metadata is not None:
            self.metadata = new_metadata

        if source is not _UNSET:
            self.source = source

        self.updated_at = datetime.now(UTC)