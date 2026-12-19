from abc import ABC, abstractmethod

from memory_on_steroids.models import AdaptiveModel


class AdaptiveStateStore(ABC):
    """Abstract interface for persisting adaptive model state"""

    @abstractmethod
    def load(self,agent_id:str)->AdaptiveModel | None:
        """Load an agent's adaptive model, or return None."""
        raise NotImplementedError

    @abstractmethod
    def save(self, agent_id: str, model: AdaptiveModel)-> None:
        """Persist an agent's adaptive model."""
        raise NotImplementedError

    @abstractmethod
    def reset (self, agent_id: str)->bool:
        """Remove an agent's adaptive model state."""
        raise NotImplementedError
