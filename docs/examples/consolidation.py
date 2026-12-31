"""End-to-end example of memory consolidation.

The similarity and consolidation providers below are deterministic teaching
implementations. They do not call an LLM or an embedding model. Replace them
with application-specific implementations when integrating the library.
"""

from __future__ import annotations

from memory_on_steroids.consolidation.applier import ConsolidationApplier
from memory_on_steroids.consolidation.base import ConsolidationProvider
from memory_on_steroids.consolidation.candidate_selector import CandidateSelector
from memory_on_steroids.consolidation.engine import ConsolidationEngine
from memory_on_steroids.consolidation.similarity import SimilarityProvider
from memory_on_steroids.consolidation.threshold_grouper import (
    ThresholdMemoryGrouper,
)
from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.models.consolidation import ConsolidationResult
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


class TokenJaccardSimilarity(SimilarityProvider):
    """A small, deterministic token-overlap similarity provider.

    This is useful for demonstrating the interface, not for production
    semantic similarity. Real applications can use embeddings or another
    domain-specific similarity measure.
    """

    @staticmethod
    def _tokens(content: str) -> set[str]:
        return {
            token.strip(".,!?;:()[]{}").lower()
            for token in content.split()
            if token.strip(".,!?;:()[]{}")
        }

    def similarity(self, memory_a: Memory, memory_b: Memory) -> float:
        tokens_a = self._tokens(memory_a.content)
        tokens_b = self._tokens(memory_b.content)
        union = tokens_a | tokens_b

        if not union:
            return 0.0

        return len(tokens_a & tokens_b) / len(union)


class DemonstrationConsolidationProvider(ConsolidationProvider):
    """Creates a readable summary without an external language model."""

    def consolidate(self, memories: list[Memory]) -> ConsolidationResult:
        if not memories:
            raise ValueError("memories cannot be empty")

        # A real provider would synthesize and deduplicate the information.
        # This example keeps the source statements visible for transparency.
        statements = " ".join(memory.content for memory in memories)
        content = f"Consolidated knowledge: {statements}"

        return ConsolidationResult(
            content=content,
            source_memory_ids=[memory.id for memory in memories],
            confidence=0.9,
        )


def main() -> None:
    store = InMemoryStore()

    source_memories = [
        Memory(
            content="The student prefers computer science and software engineering.",
            memory_type=MemoryType.EPISODIC,
            source="counselling-session",
            metadata={"topic": "academic-preference"},
        ),
        Memory(
            content="The student is interested in computer science and software development.",
            memory_type=MemoryType.EPISODIC,
            source="counselling-session",
            metadata={"topic": "academic-preference"},
        ),
        Memory(
            content="The student prefers colleges located in Bangalore.",
            memory_type=MemoryType.EPISODIC,
            source="counselling-session",
            metadata={"topic": "location-preference"},
        ),
        Memory(
            content="The student wants a college in Bangalore with good campus facilities.",
            memory_type=MemoryType.EPISODIC,
            source="counselling-session",
            metadata={"topic": "location-preference"},
        ),
        Memory(
            content="The student asked about the application deadline.",
            memory_type=MemoryType.EPISODIC,
            source="counselling-session",
            metadata={"topic": "application-deadline"},
        ),
    ]

    for memory in source_memories:
        store.add(memory)

    # CandidateSelector selects episodic memories by default. The optional
    # query can narrow candidates using the supported storage filters.
    selector = CandidateSelector(store)

    # Similarity threshold grouping uses connected components. A pair of
    # memories becomes part of the same group when its score meets threshold.
    grouper = ThresholdMemoryGrouper(
        similarity_provider=TokenJaccardSimilarity(),
        threshold=0.20,
    )

    engine = ConsolidationEngine(
        candidate_selector=selector,
        memory_grouper=grouper,
        consolidation_provider=DemonstrationConsolidationProvider(),
    )

    batch = engine.consolidate(
        query=MemoryQuery(
            memory_type=MemoryType.EPISODIC,
            source="counselling-session",
        )
    )

    print(f"Consolidated groups: {len(batch.results)}")
    print(f"Ungrouped memories: {len(batch.ungrouped_memory_ids)}")

    for index, result in enumerate(batch.results, start=1):
        print(f"\nGroup {index}")
        print(f"  Content: {result.content}")
        print(f"  Confidence: {result.confidence:.2f}")
        print("  Source memory IDs:")
        for memory_id in result.source_memory_ids:
            print(f"    - {memory_id}")

    if batch.ungrouped_memory_ids:
        print("\nMemories not included in a group:")
        for memory_id in batch.ungrouped_memory_ids:
            print(f"  - {memory_id}")

    # ConsolidationEngine produces results but does not persist them.
    # ConsolidationApplier writes each result as a semantic memory and
    # records source IDs in metadata for provenance.
    applier = ConsolidationApplier(store)
    applied_memories = [
        applier.apply(result, importance=0.85)
        for result in batch.results
    ]

    print(f"\nSemantic memories created: {len(applied_memories)}")
    for memory in applied_memories:
        provenance = memory.metadata["consolidation"]["source_memory_ids"]
        print(f"  - {memory.id}: derived from {len(provenance)} episodic memories")

    # Applying the same result again is idempotent: the existing semantic
    # memory with the same source-memory ID set is returned.
    if batch.results:
        first_result = batch.results[0]
        first_applied = applied_memories[0]
        repeated = applier.apply(first_result, importance=0.85)
        print(
            "\nIdempotency check: "
            f"{'passed' if repeated.id == first_applied.id else 'failed'}"
        )

    # The original episodic memories are preserved. Consolidation adds
    # semantic memories; it does not delete the source records.
    remaining_episodic = store.search(
        MemoryQuery(memory_type=MemoryType.EPISODIC)
    )
    semantic_memories = store.search(
        MemoryQuery(
            memory_type=MemoryType.SEMANTIC,
            source="consolidation",
        )
    )
    print(f"\nOriginal episodic memories still stored: {len(remaining_episodic)}")
    print(f"Consolidated semantic memories stored: {len(semantic_memories)}")

    # The applier can expose source IDs already used in a consolidation run.
    already_consolidated = applier.get_consolidated_source_ids()
    print(f"Source memories represented in consolidation: {len(already_consolidated)}")

    # To exclude previously consolidated candidates in a later run, provide
    # the applier method to CandidateSelector:
    selector_with_exclusion = CandidateSelector(
        store,
        consolidated_source_ids_provider=applier.get_consolidated_source_ids,
    )
    remaining_candidates = selector_with_exclusion.select(
        exclude_consolidated=True
    )
    print(
        "Unconsolidated episodic candidates remaining: "
        f"{len(remaining_candidates)}"
    )


if __name__ == "__main__":
    main()
