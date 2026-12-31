# Observability

Observability provides a lightweight event interface for inspecting activity inside Memory on Steroids. Components can emit structured events, and application-defined observers can consume those events for logging, metrics, tracing, monitoring, or debugging.

The observability subsystem is intentionally small. It defines an event model, an observer interface, and an in-process event emitter. It does not require a particular logging framework, metrics backend, tracing vendor, or monitoring service.

This document describes the implementation in version `0.1.0`.

## Architecture

The observability subsystem has three core elements:

| Component | Responsibility |
| --- | --- |
| `ObservabilityEvent` | Immutable event envelope containing a name, timestamp, component, and metadata dictionary. |
| `EventObserver` | Abstract interface implemented by event consumers. |
| `EventEmitter` | Maintains registered observers and distributes events to them. |

```mermaid
flowchart LR
    A[Memory subsystem component] --> B[EventEmitter.emit]
    B --> C[Registered observer list]
    C --> D[Logging observer]
    C --> E[Metrics observer]
    C --> F[Custom observer]
    D --> G[Application monitoring]
    E --> G
    F --> G
```

Components do not need to know which observers are registered or which external monitoring tools those observers use. They only need an `EventEmitter` instance and the ability to emit an `ObservabilityEvent`.

## ObservabilityEvent

`ObservabilityEvent` is a frozen dataclass defined in `memory_on_steroids.observability.models`.

```python
from memory_on_steroids.observability.models import ObservabilityEvent

event = ObservabilityEvent(
    name="retrieval.completed",
    component="retrieval",
    metadata={
        "duration_ms": 12.4,
        "result_count": 5,
    },
)
```

Fields:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `str` | Required | Event identifier, such as `retrieval.completed`. |
| `timestamp` | `datetime` | Current UTC time | Time at which the event object is created. |
| `component` | `str` | `""` | Component that emitted the event. |
| `metadata` | `dict[str, Any]` | New empty dictionary | Event-specific structured data. |

### Validation

The model validates the following:

- `name` must be a string and cannot be empty or whitespace-only.
- `timestamp` must be a `datetime` instance.
- `timestamp` must be timezone-aware.
- `component` must be a string.
- `metadata` must be a dictionary.

If no timestamp is supplied, the default factory creates a timezone-aware UTC timestamp.

The dataclass is frozen, so its top-level fields cannot be reassigned after construction. The constructor also makes a shallow copy of the supplied metadata dictionary. This prevents later changes to the original dictionary from changing the event's top-level metadata mapping.

The metadata dictionary itself remains mutable, and the copy is shallow. Nested mutable values are not recursively copied. Observers should therefore treat event metadata as read-only and avoid mutating it.

### Event naming

The current implementation uses dotted names, generally following:

```text
component.action
```

Examples include:

- `retrieval.started`
- `retrieval.completed`
- `lifecycle.scoring.completed`
- `consolidation.failed`

Event names are strings, not an enum. Applications can define their own names when emitting custom events, provided they construct a valid `ObservabilityEvent`.

## EventObserver

`EventObserver` is the abstract interface for consumers.

```python
from abc import ABC, abstractmethod
from memory_on_steroids.observability.models import ObservabilityEvent


class EventObserver(ABC):
    @abstractmethod
    def on_event(self, event: ObservabilityEvent) -> None:
        ...
```

An observer implements `on_event()` and receives each event dispatched by the emitter.

The method is synchronous. The emitter calls observers directly in the process that emitted the event. The library does not create a background worker or queue.

## EventEmitter

Create an emitter:

```python
from memory_on_steroids.observability.emitter import EventEmitter

event_emitter = EventEmitter()
```

The emitter maintains an in-memory list of registered observers.

### Register an observer

```python
event_emitter.register(observer)
```

The observer must be an instance of `EventObserver`.

- Passing an object that is not an `EventObserver` raises `TypeError`.
- Registering the same observer instance more than once raises `ValueError`.

### Unregister an observer

```python
event_emitter.unregister(observer)
```

The observer must already be registered. Attempting to unregister an unknown observer raises `ValueError`.

### Emit an event

```python
event_emitter.emit(
    ObservabilityEvent(
        name="application.operation.completed",
        component="application",
        metadata={"operation": "example"},
    )
)
```

The event must be an `ObservabilityEvent` instance. Otherwise, `emit()` raises `TypeError`.

The emitter iterates over a copy of its observer list. This means changes to the registered-observer list made during event delivery do not change the list currently being iterated.

Each observer is called in sequence:

```python
observer.on_event(event)
```

If an observer raises an exception, the emitter catches it and logs the exception with the standard Python `logging` module. It then continues dispatching the event to the remaining observers.

An observer failure therefore does not normally propagate back to the component that emitted the event.

This exception isolation applies to exceptions raised by `observer.on_event()`. It does not mean every failure in the observability system is silently ignored: invalid event types are rejected before dispatch.

## Building an observer

### Console logging observer

The following observer uses Python's standard logging module:

```python
import logging

from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.models import ObservabilityEvent

logger = logging.getLogger("memory_on_steroids.events")


class LoggingObserver(EventObserver):
    def on_event(self, event: ObservabilityEvent) -> None:
        logger.info(
            "event=%s component=%s timestamp=%s metadata=%s",
            event.name,
            event.component,
            event.timestamp.isoformat(),
            event.metadata,
        )
```

Register it:

```python
event_emitter = EventEmitter()
logging_observer = LoggingObserver()

event_emitter.register(logging_observer)
```

Pass the same emitter to components that support observability:

```python
retrieval_engine = RetrievalEngine(
    store=store,
    event_emitter=event_emitter,
)
```

When retrieval runs, the observer receives the retrieval events emitted by the engine.

### In-memory collection observer

For tests or local debugging, an observer can collect events:

```python
from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.models import ObservabilityEvent


class CollectingObserver(EventObserver):
    def __init__(self) -> None:
        self.events: list[ObservabilityEvent] = []

    def on_event(self, event: ObservabilityEvent) -> None:
        self.events.append(event)
```

Example:

```python
collector = CollectingObserver()
event_emitter = EventEmitter()
event_emitter.register(collector)

event_emitter.emit(
    ObservabilityEvent(
        name="example.completed",
        component="example",
        metadata={"count": 3},
    )
)

assert len(collector.events) == 1
assert collector.events[0].name == "example.completed"
```

A collecting observer is useful for asserting that a component emitted the expected event and metadata in a test.

## Events emitted by built-in components

The event names and metadata below reflect the current source implementation. Components emit events only when an `EventEmitter` is supplied to them.

### Retrieval events

`RetrievalEngine` emits:

| Event | When | Metadata |
| --- | --- | --- |
| `retrieval.started` | At the start of `retrieve()`. | `query_length` |
| `retrieval.completed` | After ranking, fusion, and pagination complete. | `duration_ms`, `result_count` |

`query_length` is the length of the query string, not the query text itself. This provides a basic measure without placing the query content directly into the event metadata.

`result_count` is the number of memories returned after pagination. It is not the number of candidate memories retrieved from storage.

The engine calculates duration using `perf_counter()`.

The current retrieval implementation does not wrap the full operation in a `try/finally` that emits a failure event. If storage, ranking, lifecycle scoring, or fusion raises an exception, `retrieval.completed` is not emitted. There is no built-in `retrieval.failed` event in this version.

### Lifecycle events

`LifecycleEngine` emits events for individual scoring and batch scoring.

| Event | When | Metadata |
| --- | --- | --- |
| `lifecycle.scoring.started` | Before scoring one memory. | `memory_id`, `memory_type` |
| `lifecycle.scoring.completed` | After one memory has been scored. | `memory_id`, `score`, `duration_ms` |
| `lifecycle.batch_scoring.started` | Before batch scoring. | `memory_count` |
| `lifecycle.batch_scoring.completed` | After batch scoring. | `memory_count`, `scored_count`, `duration_ms` |

The single-memory completion event reports the lifecycle score. The batch completion event reports the number of input memories and the number of scores produced.

The current lifecycle implementation does not define matching `lifecycle.scoring.failed` or `lifecycle.batch_scoring.failed` events. An exception during scoring can therefore result in a start event without a corresponding completion event.

### Adaptive learning events

`AdaptiveLearningCoordinator` emits:

| Event | When | Metadata |
| --- | --- | --- |
| `adaptive_learning.started` | At the start of a learning operation. | `agent_id`, `memory_id` |
| `adaptive_learning.feedback_processed` | After the learner has produced an updated model. | `agent_id`, `memory_id` |
| `adaptive_learning.completed` | After the updated model has been saved. | `agent_id`, `memory_id`, `duration_ms` |
| `adaptive_learning.failed` | When an exception is caught by the learning operation. | `agent_id`, `memory_id`, `error_type`, `duration_ms` |

`feedback_processed` occurs before the updated model is saved to the adaptive state store. `completed` is emitted after the save call succeeds.

The failed event reports the exception class name through `error_type`. It does not include the exception message or traceback in its metadata. The coordinator re-raises the original exception after attempting to emit the failure event.

### Consolidation events

`ConsolidationEngine` emits:

| Event | When | Metadata |
| --- | --- | --- |
| `consolidation.started` | At the beginning of a consolidation run. | Empty dictionary |
| `consolidation.candidates_selected` | After candidate selection. | `candidate_count` |
| `consolidation.grouping_completed` | After grouping. | `group_count`, `ungrouped_count` |
| `consolidation.completed` | After a successful run, including a run with no candidates. | `candidate_count`, `group_count`, `ungrouped_count`, `result_count`, `duration_ms` |
| `consolidation.failed` | When an exception escapes the engine's consolidation operation. | `error_type`, `duration_ms` |

The completion event counts generated `ConsolidationResult` objects. It does not count persisted semantic memories because the engine does not call `ConsolidationApplier`.

The failure event reports the exception type, not the full exception message or traceback. The engine re-raises the original exception.

### Event inventory

The built-in event names in this release are:

```text
retrieval.started
retrieval.completed

lifecycle.scoring.started
lifecycle.scoring.completed
lifecycle.batch_scoring.started
lifecycle.batch_scoring.completed

adaptive_learning.started
adaptive_learning.feedback_processed
adaptive_learning.completed
adaptive_learning.failed

consolidation.started
consolidation.candidates_selected
consolidation.grouping_completed
consolidation.completed
consolidation.failed
```

This inventory is a description of the current implementation, not a promise that every operation has a start, completion, and failure event. In particular, retrieval and lifecycle scoring do not currently emit failure events.

## Wiring one emitter across components

An application can create one emitter and pass it to multiple components:

```python
from memory_on_steroids.observability.emitter import EventEmitter

event_emitter = EventEmitter()
event_emitter.register(LoggingObserver())

retrieval_engine = RetrievalEngine(
    store=store,
    event_emitter=event_emitter,
)

lifecycle_engine = LifecycleEngine(
    config=memory_config,
    event_emitter=event_emitter,
)

consolidation_engine = ConsolidationEngine(
    candidate_selector=selector,
    memory_grouper=grouper,
    consolidation_provider=provider,
    event_emitter=event_emitter,
)
```

The same observer can receive events from all these components. The `component` field identifies the emitting subsystem, while `name` identifies the operation.

The adaptive learning coordinator can use the same emitter:

```python
coordinator = AdaptiveLearningCoordinator(
    learner=learner,
    feature_extractor=feature_extractor,
    state_store=state_store,
    event_emitter=event_emitter,
)
```

Only pass the emitter to components whose constructors expose an `event_emitter` parameter.

## Integrating with metrics and monitoring systems

The library does not include a metrics backend. An observer can translate events into the application's monitoring system.

For example, a metrics observer could count completed retrievals and record their durations:

```python
from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.models import ObservabilityEvent


class RetrievalMetricsObserver(EventObserver):
    def __init__(self, metrics_client) -> None:
        self.metrics_client = metrics_client

    def on_event(self, event: ObservabilityEvent) -> None:
        if event.name == "retrieval.completed":
            self.metrics_client.increment("memory_retrieval_completed")
            self.metrics_client.observe(
                "memory_retrieval_duration_ms",
                event.metadata["duration_ms"],
            )
```

`metrics_client` is an application-provided dependency. The example does not assume a particular metrics package or API.

Useful operational measurements include:

- Retrieval duration and result count.
- Lifecycle scoring duration and score distributions.
- Consolidation candidate count, group count, and result count.
- Adaptive learning duration and failure count.
- Observer failures.

Be deliberate when exporting metadata. Memory IDs and agent IDs can be sensitive or linkable identifiers in an application. Avoid sending them to third-party monitoring systems unless the application's privacy and retention requirements permit it. Prefer aggregation, pseudonymous identifiers, or omission when detailed identifiers are unnecessary.

## Testing observers

A component's events can be tested with a collecting observer:

```python
collector = CollectingObserver()
emitter = EventEmitter()
emitter.register(collector)

engine = RetrievalEngine(
    store=store,
    event_emitter=emitter,
)

engine.retrieve(query="project")

event_names = [event.name for event in collector.events]

assert "retrieval.started" in event_names
assert "retrieval.completed" in event_names
```

Observer exception isolation can be tested separately:

```python
class BrokenObserver(EventObserver):
    def on_event(self, event: ObservabilityEvent) -> None:
        raise RuntimeError("observer failed")


collector = CollectingObserver()
emitter = EventEmitter()

emitter.register(BrokenObserver())
emitter.register(collector)

emitter.emit(
    ObservabilityEvent(
        name="test.completed",
        component="test",
    )
)

assert len(collector.events) == 1
```

The emitter logs the exception from `BrokenObserver` and continues to `CollectingObserver`.

Tests that assert failure behavior should verify both that the component re-raises its operational exception and that an expected failure event is emitted where the component implements one.

## Operational characteristics

### Synchronous dispatch

Observers execute synchronously inside `emit()`. Slow observers increase the latency of the operation that emitted the event.

Keep observer handlers short. For expensive export work, an observer can enqueue a small event representation into an application-managed queue, then let a separate worker perform network I/O.

The queue, worker, retry policy, and delivery guarantees are application responsibilities.

### In-process delivery

The emitter stores observers in a Python list. It does not persist events, replay them after a restart, or distribute them across processes.

Events are best-effort in-process notifications, not a durable event log.

### Observer failure isolation

An exception from one observer is logged and does not stop delivery to the remaining observers. This protects the main operation from ordinary observer-handler exceptions.

However, this does not guarantee successful delivery to an external service. A logging observer may log an export failure, and a metrics observer may lose a measurement. Applications that require reliable delivery need their own buffering and retry design.

### Registration and concurrency

The emitter does not provide explicit synchronization around observer registration, unregistration, or dispatch. It copies the observer list before iterating, which protects the current iteration from list changes, but it is not a general thread-safety guarantee.

If an application registers or unregisters observers concurrently with event emission, it should coordinate those operations externally.

### Event payload design

Metadata is an open dictionary. Different events have different keys, and the library does not define a global metadata schema or version field.

Observers should branch on `event.name` and validate the metadata keys they consume. Do not assume all events contain `duration_ms`, `memory_id`, or any other common field.

## Current limitations

In version `0.1.0`:

- Event delivery is synchronous and in-process.
- There is no built-in queue, background worker, durable event store, or replay mechanism.
- There is no built-in integration for OpenTelemetry, Prometheus, Datadog, or other monitoring systems.
- Event metadata is a flexible dictionary rather than a versioned schema per event.
- Not all components emit failure events.
- Retrieval does not currently emit a `retrieval.failed` event.
- Lifecycle scoring does not currently emit failure events.
- The emitter does not guarantee thread-safe registration or dispatch.
- The consolidation applier does not currently emit events.
- Observer exceptions are logged, but there is no built-in observer-failure metric or callback.

The observer interface is an extension point for applications that need richer telemetry without coupling the core package to a particular observability stack.

## Related documentation

- [Retrieval](retrieval.md): retrieval events and retrieval pipeline.
- [Memory lifecycle](../concepts/memory-lifecycle.md): lifecycle scoring events.
- [Adaptive learning](adaptive-learning.md): adaptive learning feedback and events.
- [Consolidation](consolidation.md): consolidation workflow and events.
- [Architecture](../ARCHITECTURE.md): system-level component boundaries.
