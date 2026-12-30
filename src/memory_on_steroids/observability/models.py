from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class ObservabilityEvent:
    """Represents an event emitted by the memory system."""

    name: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    component: str = ""
    metadata: dict[str,Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")

        if not self.name.strip():
            raise ValueError('name cannot be empty')

        if not isinstance(self.timestamp,datetime):
            raise TypeError("timestamp must be a datetime instance")

        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")

        if not isinstance(self.component,str):
            raise TypeError("component must be a string")

        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary")

        object.__setattr__(self,"metadata",dict(self.metadata  ))