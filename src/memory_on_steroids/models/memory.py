from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from memory_on_steroids.types.memory_type import MemoryType

@dataclass
class Memory:
    """Represents a single memory record"""

    content: str
    memory_type: MemoryType

    id: str = field(default_factory=lambda: str(uuid4()))

    created_at: datetime = field(default_factory=lambda:datetime.now(timezone.utc))

    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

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