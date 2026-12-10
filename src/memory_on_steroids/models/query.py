from dataclasses import dataclass
from datetime import datetime
from typing import Any

from memory_on_steroids.types import MemoryType


@dataclass
class MemoryQuery:
    """Defines the criteria for retrieving memories."""

    query: str | None = None
    memory_type: MemoryType | None = None
    source: str | None = None
    metadata: dict[str, Any] | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None
    limit: int | None = None
    offset: int =0

    def __post_init__(self) -> None:
        if self.limit is not None and self.limit < 0:
            raise ValueError("limit cannot be negative.")

        if self.offset <0:
            raise ValueError("offset cannot be negative.")

        for name, value in (
            ("created_after", self.created_after),
            ("created_before", self.created_before),
        ):
            if value is not None and (
                value.tzinfo is None or value.utcoffset() is None
            ):
                raise ValueError(f"{name} must be timezone-aware")

        if (
            self.created_after is not None
            and self.created_before is not None
            and self.created_after > self.created_before
        ):
            raise ValueError(
                "created_after cannot be later than created_before"
            )