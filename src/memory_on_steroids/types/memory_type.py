from enum import StrEnum


class MemoryType(StrEnum):
    """Supported memory types for AI agents."""

    WORKING = "working"
    EPISODIC ="episodic"
    SEMANTIC = "semantic"
    PROCEDURAL ="procedural"