from memory_on_steroids.consolidation.applier import ConsolidationApplier
from memory_on_steroids.consolidation.base import ConsolidationProvider
from memory_on_steroids.consolidation.candidate_selector import CandidateSelector
from memory_on_steroids.consolidation.engine import ConsolidationEngine
from memory_on_steroids.consolidation.similarity import SimilarityProvider
from memory_on_steroids.consolidation.threshold_grouper import ThresholdMemoryGrouper
from memory_on_steroids.models import ConsolidationResult, Memory
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


class TestSimilarityProvider(SimilarityProvider):
    def similarity(self, memory_a: Memory, memory_b: Memory) -> float:
        pair = {memory_a.content, memory_b.content}

        if pair == {"Memory A", "Memory B"}:
            return 0.95

        return 0.1


class TestConsolidationProvider(ConsolidationProvider):
    def consolidate(self, memories: list[Memory]) -> ConsolidationResult:
        return ConsolidationResult(
            content="Consolidated information from Memory A and Memory B.",
            source_memory_ids=[memory.id for memory in memories],
            confidence=0.95,
        )


def test_consolidation_engine_applier_end_to_end():
    store = InMemoryStore()

    memory_a = Memory(
        content="Memory A",
        memory_type=MemoryType.EPISODIC,
    )
    memory_b = Memory(
        content="Memory B",
        memory_type=MemoryType.EPISODIC,
    )
    memory_c = Memory(
        content="Memory C",
        memory_type=MemoryType.EPISODIC,
    )

    store.add(memory_a)
    store.add(memory_b)
    store.add(memory_c)

    applier = ConsolidationApplier(memory_store=store)

    selector = CandidateSelector(
        store=store,
        consolidated_source_ids_provider=applier.get_consolidated_source_ids,
    )

    grouper = ThresholdMemoryGrouper(
        similarity_provider=TestSimilarityProvider(),
        threshold=0.8,
    )

    engine = ConsolidationEngine(
        candidate_selector=selector,
        memory_grouper=grouper,
        consolidation_provider=TestConsolidationProvider(),
    )

    batch = engine.consolidate()

    assert len(batch.results) == 1
    assert batch.ungrouped_memory_ids == [memory_c.id]

    result = batch.results[0]

    assert set(result.source_memory_ids) == {memory_a.id, memory_b.id}

    consolidated_memory = applier.apply(result)

    assert consolidated_memory.memory_type == MemoryType.SEMANTIC
    assert consolidated_memory.source == "consolidation"
    assert consolidated_memory.metadata["consolidation"]["source_memory_ids"] == (
        result.source_memory_ids
    )

    remaining_candidates = selector.select(exclude_consolidated=True)

    assert [memory.id for memory in remaining_candidates] == [memory_c.id]

    store_size_before = len(store.list())

    duplicate = applier.apply(result)

    assert duplicate.id == consolidated_memory.id
    assert len(store.list()) == store_size_before