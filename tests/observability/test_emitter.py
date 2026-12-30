
import pytest

from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent


class MockObserver(EventObserver):
    def __init__(self):
        self.events = []

    def on_event(self, event: ObservabilityEvent) -> None:
        self.events.append(event)


class FailingObserver(EventObserver):
    def on_event(self, event: ObservabilityEvent) -> None:
        raise RuntimeError("Observer failed")


def test_register_accepts_valid_observer():
    emitter = EventEmitter()
    observer = MockObserver()

    emitter.register(observer)

    assert observer in emitter._observers


def test_register_rejects_invalid_observer():
    emitter = EventEmitter()

    with pytest.raises(TypeError, match="observer"):
        emitter.register("invalid observer")


def test_register_rejects_duplicate_observer():
    emitter = EventEmitter()
    observer = MockObserver()

    emitter.register(observer)

    with pytest.raises(ValueError, match="already registered"):
        emitter.register(observer)


def test_unregister_removes_observer():
    emitter = EventEmitter()
    observer = MockObserver()

    emitter.register(observer)
    emitter.unregister(observer)

    assert observer not in emitter._observers


def test_unregister_rejects_unknown_observer():
    emitter = EventEmitter()

    with pytest.raises(ValueError, match="not registered"):
        emitter.unregister(MockObserver())


def test_emit_delivers_event_to_observer():
    emitter = EventEmitter()
    observer = MockObserver()
    event = ObservabilityEvent(name="retrieval.completed")

    emitter.register(observer)
    emitter.emit(event)

    assert observer.events == [event]


def test_emit_delivers_event_to_multiple_observers():
    emitter = EventEmitter()
    observer_1 = MockObserver()
    observer_2 = MockObserver()
    event = ObservabilityEvent(name="retrieval.completed")

    emitter.register(observer_1)
    emitter.register(observer_2)

    emitter.emit(event)

    assert observer_1.events == [event]
    assert observer_2.events == [event]


def test_emit_rejects_invalid_event():
    emitter = EventEmitter()

    with pytest.raises(TypeError, match="event"):
        emitter.emit("invalid event")


def test_emit_continues_when_observer_fails():
    emitter = EventEmitter()
    failing_observer = FailingObserver()
    working_observer = MockObserver()
    event = ObservabilityEvent(name="retrieval.completed")

    emitter.register(failing_observer)
    emitter.register(working_observer)

    emitter.emit(event)

    assert working_observer.events == [event]


def test_unregistered_observer_does_not_receive_events():
    emitter = EventEmitter()
    observer = MockObserver()
    event = ObservabilityEvent(name="retrieval.completed")

    emitter.register(observer)
    emitter.unregister(observer)
    emitter.emit(event)

    assert observer.events == []
