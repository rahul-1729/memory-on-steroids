from abc import ABC, abstractmethod

from memory_on_steroids.observability.models import ObservabilityEvent


class EventObserver(ABC):
    """Base interface for observability event consumers."""

    @abstractmethod
    def on_event(self,event:ObservabilityEvent) -> None:
        """Handle an observability event."""
        raise NotImplementedError