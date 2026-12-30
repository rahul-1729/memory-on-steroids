import logging

logger = logging.getLogger(__name__)

from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.models import ObservabilityEvent


class EventEmitter:
    """Distributes observability events to registered observers."""

    def __init__(self) -> None:
        self._observers: list[EventObserver] = []

    def register(self,observer: EventObserver) -> None:
        """Register an observer."""

        if not isinstance(observer, EventObserver):
            raise TypeError("observer must be an EventObserver instance")

        if observer in self._observers:
            raise ValueError("observer is already registered")

        self._observers.append(observer)

    def unregister(self,observer: EventObserver) -> None:
        """Unregistered an observer."""
        if observer not in self._observers:
            raise ValueError("observer is not registered")

        self._observers.remove(observer)

    def emit (self, event: ObservabilityEvent) -> None:
        """Send an event to all registered observers."""

        if not isinstance(event, ObservabilityEvent):
            raise TypeError("event must be an ObservabilityEvent instance")

        for observer in self._observers.copy():
            try:
                observer.on_event(event)
            except Exception:
                logger.exception("Observer failed while handling an observability event")