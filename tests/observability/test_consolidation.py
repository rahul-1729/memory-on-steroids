import pytest

from memory_on_steroids.consolidation.engine import ConsolidationEngine
from memory_on_steroids.consolidation.models import GroupingResult
from memory_on_steroids.models import Memory
from memory_on_steroids.models.consolidation import ConsolidationResult
from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.emitter import EventEmitter
from memory_on_steroids.observability.models import ObservabilityEvent
from memory_on_steroids.types import MemoryType


class MockObserver(EventObserver):
    def __init__(self):
        self.events = []

    def on_event(self, event: ObservabilityEvent) -> None:
        self.events.append(event)


@pytest.fixture
def setup_engine():
    memories = [
        Memory(
            id="mem_1",
            content="User prefers Python.",
            memory_type=MemoryType.EPISODIC,
        ),
        Memory(
            id="mem_2",
            content="User builds AI agents.",
            memory_type=MemoryType.EPISODIC,
        ),
    ]

    class MockCandidateSelector:
        def select(self, query):
            return memories

    class MockMemoryGrouper:
        def group(self, candidates):
            return GroupingResult(
                groups=[["mem_1", "mem_2"]],
                ungrouped_memory_ids=[],
            )

    class MockConsolidationProvider:
        def consolidate(self, group):
            return ConsolidationResult(
                content="User prefers Python and builds AI agents.",
                source_memory_ids=["mem_1", "mem_2"],
            )

    emitter = EventEmitter()
    observer = MockObserver()
    emitter.register(observer)

    engine = ConsolidationEngine(
        candidate_selector=MockCandidateSelector(),
        memory_grouper=MockMemoryGrouper(),
        consolidation_provider=MockConsolidationProvider(),
        event_emitter=emitter,
    )

    return engine, observer


def test_consolidation_started_event(setup_engine):
    engine, observer = setup_engine

    engine.consolidate()

    assert observer.events[0].name == "consolidation.started"


def test_candidates_selected_event_contains_count(setup_engine):
    engine, observer = setup_engine

    engine.consolidate()

    event = next(
        event for event in observer.events
        if event.name == "consolidation.candidates_selected"
    )

    assert event.metadata["candidate_count"] == 2


def test_grouping_completed_event_contains_counts(setup_engine):
    engine, observer = setup_engine

    engine.consolidate()

    event = next(
        event for event in observer.events
        if event.name == "consolidation.grouping_completed"
    )

    assert event.metadata["group_count"] == 1
    assert event.metadata["ungrouped_count"] == 0


def test_consolidation_completed_event_contains_metadata(setup_engine):
    engine, observer = setup_engine

    engine.consolidate()

    event = next(
        event for event in observer.events
        if event.name == "consolidation.completed"
    )

    assert event.metadata["candidate_count"] == 2
    assert event.metadata["group_count"] == 1
    assert event.metadata["result_count"] == 1
    assert event.metadata["duration_ms"] >= 0


def test_empty_candidates_emit_completed_event():
    class EmptyCandidateSelector:
        def select(self, query):
            return []

    class UnusedGrouper:
        def group(self, candidates):
            raise AssertionError("Grouper should not be called")

    class UnusedProvider:
        def consolidate(self, group):
            raise AssertionError("Provider should not be called")

    emitter = EventEmitter()
    observer = MockObserver()
    emitter.register(observer)

    engine = ConsolidationEngine(
        candidate_selector=EmptyCandidateSelector(),
        memory_grouper=UnusedGrouper(),
        consolidation_provider=UnusedProvider(),
        event_emitter=emitter,
    )

    result = engine.consolidate()

    assert result.results == []
    assert [event.name for event in observer.events] == [
        "consolidation.started",
        "consolidation.candidates_selected",
        "consolidation.completed",
    ]


def test_consolidation_failure_emits_failed_event():
    class FailingCandidateSelector:
        def select(self, query):
            raise RuntimeError("Candidate selection failed")

    class UnusedGrouper:
        def group(self, candidates):
            raise AssertionError("Grouper should not be called")

    class UnusedProvider:
        def consolidate(self, group):
            raise AssertionError("Provider should not be called")

    emitter = EventEmitter()
    observer = MockObserver()
    emitter.register(observer)

    engine = ConsolidationEngine(
        candidate_selector=FailingCandidateSelector(),
        memory_grouper=UnusedGrouper(),
        consolidation_provider=UnusedProvider(),
        event_emitter=emitter,
    )

    with pytest.raises(RuntimeError, match="Candidate selection failed"):
        engine.consolidate()

    event = observer.events[-1]

    assert event.name == "consolidation.failed"
    assert event.metadata["error_type"] == "RuntimeError"
    assert event.metadata["duration_ms"] >= 0