from abc import ABC, abstractmethod
from datetime import datetime

from memory_on_steroids.models.memory import Memory


class LifecycleStrategy(ABC):
    """Base interface for memory lifecycle scoring strategies."""

    @abstractmethod
    def score(self, memory: Memory,*,now:datetime, decay_rate: float, agent_id: str | None=None)->float:
        """Return a normalized lifecycle score between 0.0 and 1.0"""
        raise NotImplementedError