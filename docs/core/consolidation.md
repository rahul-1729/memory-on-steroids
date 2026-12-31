# Memory Consolidation

Memory consolidation transforms groups of related episodic memories into more compact, structured knowledge. The consolidation subsystem separates candidate selection, similarity measurement, grouping, knowledge generation, validation, and persistence.

This separation is intentional. The consolidation engine coordinates the process and returns validated results. It does not write consolidated memories to the store. Persistence is handled separately by `ConsolidationApplier`.

This document describes the implementation in version `0.1.0`.

## Why consolidation exists

An agent may accumulate many episodic records over time. Individual records preserve specific interactions or events, but repeatedly retrieving all of them can be inefficient and can make it harder to identify stable, reusable knowledge.

Consolidation provides a workflow for:

1. Selecting episodic memories eligible for consolidation.
2. Identifying memories that are sufficiently related.
3. Grouping related memories.
4. Asking a provider to produce structured knowledge for each group.
5. Validating that the generated result preserves the exact source-memory IDs.
6. Optionally persisting the result as a semantic memory.

The original episodic memories are not deleted by the consolidation engine or by `ConsolidationApplier`. The consolidated memory records their provenance through source IDs stored in metadata.

Consolidation is not the same as deleting old memories, summarizing every memory into one document, or automatically replacing episodic records. It is a controlled transformation that creates additional knowledge while preserving the source records.

## Architecture and responsibilities

The subsystem is composed of the following components:

| Component | Responsibility |
| --- | --- |
| `CandidateSelector` | Selects episodic memories from a `MemoryStore`, optionally excluding source IDs used by previous consolidations. |
| `SimilarityProvider` | Defines how similarity between two memories is measured. |
| `MemoryGrouper` | Defines how candidate memories are divided into groups and ungrouped records. |
| `ThresholdMemoryGrouper` | Groups memories using a similarity threshold and connected components. |
| `ConsolidationProvider` | Converts one group of memories into a `ConsolidationResult`. |
| `ConsolidationEngine` | Coordinates selection, grouping, provider calls, and validation. |
| `ConsolidationApplier` | Persists a validated result as a semantic memory and checks for an existing consolidation with the same source-ID set. |
| `ConsolidationBatchResult` | Represents all results and ungrouped IDs from one engine run. |

```mermaid
flowchart TD
    A[MemoryStore] --> B[CandidateSelector]
    B --> C[Candidate episodic memories]
    C --> D[MemoryGrouper]
    D --> E[Groups and ungrouped IDs]
    E --> F[ConsolidationEngine]
    F --> G[ConsolidationProvider per group]
    G --> H[ConsolidationResult]
    H --> I[Validate exact source IDs]
    I --> J[ConsolidationBatchResult]
    J --> K[ConsolidationApplier]
    K --> L[Semantic memory in MemoryStore]
```

The diagram represents the conceptual flow. The engine does not invoke the applier automatically. The application receives a batch and decides when and whether to apply its individual results.

## Data models

### ConsolidationResult

`ConsolidationResult` represents the output generated for one group.

```python
from memory_on_steroids.models import ConsolidationResult

result = ConsolidationResult(
    content="The user is building an AI agent and prefers Python.",
    source_memory_ids=["memory-1", "memory-2"],
    confidence=0.95,
)
```

Fields:

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `content` | `str` | Required | Consolidated knowledge. |
| `source_memory_ids` | `list[str]` | Required | IDs of the memories used to produce the result. |
| `confidence` | `float` | `1.0` | Provider-supplied confidence value in `[0, 1]`. |

Validation:

- `content` must be a string and cannot be empty or whitespace-only.
- `source_memory_ids` must be a list.
- Every source ID must be a non-empty string.
- Duplicate source IDs are rejected.
- `confidence` must be numeric, finite, and within `[0, 1]`.
- Boolean confidence values are rejected.

The model validates the shape and basic values of the result. It does not independently verify that the source IDs still exist in the memory store. The engine performs a different validation: it checks that the IDs returned by a provider exactly match the IDs of the group passed to that provider.

### GroupingResult

`GroupingResult` represents the output of a memory grouper.

```python
from memory_on_steroids.consolidation.models import GroupingResult

grouping = GroupingResult(
    groups=[
        ["memory-1", "memory-2"],
        ["memory-3", "memory-4"],
    ],
    ungrouped_memory_ids=["memory-5"],
)
```

Fields:

- `groups`: list of non-empty lists of memory IDs.
- `ungrouped_memory_ids`: IDs that were not assigned to a group.

The model checks that both fields are lists, every group is a list and non-empty, and every ID is a non-empty string. It also rejects an ID appearing more than once across all groups and the ungrouped list.

`GroupingResult` does not know which IDs were selected as candidates. `ConsolidationEngine` performs that cross-check and verifies that every selected candidate appears exactly once.

### ConsolidationBatchResult

A complete engine run returns `ConsolidationBatchResult`.

```python
from memory_on_steroids.consolidation.batch import ConsolidationBatchResult
```

Fields:

- `results`: list of `ConsolidationResult` objects, one for each successfully processed group.
- `ungrouped_memory_ids`: candidate IDs that were not placed in any group.

The batch model validates that `results` is a list of `ConsolidationResult` instances, that ungrouped IDs are non-empty strings, and that no source ID appears more than once across all results and the ungrouped IDs.

The batch contains generated results. It does not contain the newly persisted `Memory` objects, because persistence is a separate operation.

## Candidate selection

`CandidateSelector` selects episodic memories from a `MemoryStore`.

```python
from memory_on_steroids.consolidation.candidate_selector import CandidateSelector

selector = CandidateSelector(store=store)
```

Constructor:

```python
CandidateSelector(
    store: MemoryStore,
    consolidated_source_ids_provider: Callable[[], set[str]] | None = None,
)
```

- `store` is the memory-record store to query.
- `consolidated_source_ids_provider` is an optional zero-argument callable that returns the set of source-memory IDs already used in previous consolidations.

### Selection behavior

```python
candidates = selector.select()
```

When no query is provided, the selector creates a `MemoryQuery` that selects `MemoryType.EPISODIC`.

A caller can provide a query:

```python
from memory_on_steroids.models import MemoryQuery
from memory_on_steroids.types import MemoryType

query = MemoryQuery(
    memory_type=MemoryType.EPISODIC,
    source="conversation",
    limit=100,
)

candidates = selector.select(query)
```

The selector accepts a query whose `memory_type` is either `None` or `MemoryType.EPISODIC`. If another memory type is specified, it raises `ValueError`. Regardless of whether the incoming query has `memory_type=None` or `EPISODIC`, the selector constructs a store query that explicitly filters to episodic memories.

It forwards the query text, source, metadata, and creation-time bounds to the store. The selector then applies the query's offset and limit to the returned candidate list.

The query text is forwarded as part of `MemoryQuery`; whether it has any filtering effect depends on the store implementation. `InMemoryStore.search()` does not perform text search.

### Excluding previously consolidated source memories

The selector supports optional exclusion:

```python
candidates = selector.select(exclude_consolidated=True)
```

This requires `consolidated_source_ids_provider` to be configured. If it is missing, the selector raises `ValueError`.

The provider must return a `set` of non-empty strings. The selector removes candidates whose IDs are in that set.

A common configuration uses the applier's provenance lookup:

```python
applier = ConsolidationApplier(memory_store=store)

selector = CandidateSelector(
    store=store,
    consolidated_source_ids_provider=applier.get_consolidated_source_ids,
)
```

The selector does not enable exclusion by default. Its `exclude_consolidated` argument defaults to `False`.

**Important engine boundary:** `ConsolidationEngine.consolidate()` calls `candidate_selector.select(query)` without passing `exclude_consolidated=True`. Therefore, the engine's normal consolidation call does not automatically exclude previously consolidated source memories. If exclusion is required, select candidates explicitly or use a separately configured workflow that invokes the selector with that option.

## Similarity measurement

`SimilarityProvider` is an abstract interface for comparing two memories.

```python
from memory_on_steroids.consolidation.similarity import SimilarityProvider
from memory_on_steroids.models import Memory


class SimilarityProvider(ABC):
    def similarity(self, memory_a: Memory, memory_b: Memory) -> float:
        ...
```

The provider returns a similarity score in the range `[0, 1]`.

The library defines the interface but does not provide a concrete similarity implementation in this subsystem. An application can implement it using embeddings, domain-specific rules, or another similarity method.

A simple illustrative provider could be:

```python
from memory_on_steroids.consolidation.similarity import SimilarityProvider
from memory_on_steroids.models import Memory


class KeywordSimilarityProvider(SimilarityProvider):
    def similarity(self, memory_a: Memory, memory_b: Memory) -> float:
        words_a = set(memory_a.content.lower().split())
        words_b = set(memory_b.content.lower().split())

        union = words_a | words_b
        if not union:
            return 0.0

        return len(words_a & words_b) / len(union)
```

This example uses Jaccard similarity over whitespace-separated tokens. It is only a demonstration of the interface, not a production semantic-similarity model.

A production provider should define how it handles language, tokenization, short texts, empty content, model failures, and score calibration. It must return a numeric score in `[0, 1]` for every pair it compares.

## Grouping memories

`MemoryGrouper` defines the grouping interface:

```python
from memory_on_steroids.consolidation.models import GroupingResult
from memory_on_steroids.models import Memory


class MemoryGrouper(ABC):
    def group(self, memories: list[Memory]) -> GroupingResult:
        ...
```

A grouper receives the candidate memories and returns a `GroupingResult`. It is responsible for identifying related groups and reporting all remaining candidates as ungrouped.

### ThresholdMemoryGrouper

The package includes `ThresholdMemoryGrouper`, which uses a `SimilarityProvider` and a threshold.

```python
from memory_on_steroids.consolidation.threshold_grouper import (
    ThresholdMemoryGrouper,
)

grouper = ThresholdMemoryGrouper(
    similarity_provider=similarity_provider,
    threshold=0.8,
)
```

Parameters:

- `similarity_provider`: required instance of `SimilarityProvider`.
- `threshold`: numeric value from `0.0` through `1.0`, inclusive. Default: `0.8`.

Boolean thresholds are rejected. A non-numeric threshold raises `TypeError`; a non-finite or out-of-range threshold raises `ValueError`.

The `group()` method requires a list of `Memory` objects and rejects duplicate memory IDs.

### Pairwise comparison

The implementation compares every unique pair of candidate memories. For each pair, it calls:

```python
score = similarity_provider.similarity(memory_a, memory_b)
```

The score must be numeric and in `[0, 1]`. A boolean or non-numeric score raises `TypeError`. A score outside the valid range, including a non-finite value such as NaN, raises `ValueError`.

When:

\[
\operatorname{similarity}(a,b) \geq \operatorname{threshold}
\]

the grouper creates an undirected connection between the two memory IDs.

### Connected components

After pairwise comparisons, the grouper finds connected components in the resulting graph.

Two memories can end up in the same group even if their direct similarity is below the threshold, provided there is a path of threshold-qualified connections between them.

For example:

- Similarity(A, B) = `0.90`
- Similarity(B, C) = `0.87`
- Similarity(A, C) = `0.45`
- Threshold = `0.80`

A, B, and C are still placed in one group because A is connected to B and B is connected to C. This is a property of connected-component grouping, not a requirement that every pair inside a group exceed the threshold.

A candidate with no qualifying connection to any other candidate is returned in `ungrouped_memory_ids`.

The implementation uses a depth-first traversal to find components. It compares all candidate pairs, so pairwise similarity work grows quadratically with the number of candidates.

### Choosing a threshold

A lower threshold generally creates more connections and larger groups. A higher threshold generally creates fewer connections and more ungrouped memories.

The threshold should be calibrated against the behavior of the chosen similarity provider and representative data. A threshold of `0.8` is the implementation default, not a universal semantic-similarity standard.

## Consolidation providers

`ConsolidationProvider` is the abstraction that converts a group of memories into consolidated knowledge.

```python
from memory_on_steroids.consolidation.base import ConsolidationProvider
from memory_on_steroids.models import ConsolidationResult, Memory


class ConsolidationProvider(ABC):
    def consolidate(
        self,
        memories: list[Memory],
    ) -> ConsolidationResult:
        ...
```

The library defines the interface, but it does not ship a built-in LLM provider. The application is responsible for implementing the provider and choosing whether it uses an LLM, deterministic rules, or another method.

The provider must return a `ConsolidationResult` whose `source_memory_ids` exactly match the IDs of the memories it received. The engine checks this condition.

### Example provider

```python
from memory_on_steroids.consolidation.base import ConsolidationProvider
from memory_on_steroids.models import ConsolidationResult, Memory


class SimpleConsolidationProvider(ConsolidationProvider):
    def consolidate(
        self,
        memories: list[Memory],
    ) -> ConsolidationResult:
        contents = [memory.content for memory in memories]

        # Replace this illustrative logic with your summarization or
        # knowledge-extraction implementation.
        consolidated_content = " | ".join(contents)

        return ConsolidationResult(
            content=consolidated_content,
            source_memory_ids=[memory.id for memory in memories],
            confidence=0.9,
        )
```

This provider is deliberately simple. A production provider should preserve important facts, avoid inventing details, resolve contradictions explicitly, and return provenance for every source memory used.

If an LLM is used, the prompt should instruct it to distinguish supported facts from uncertainty and to preserve conflicting information rather than silently choosing one version. The provider should validate structured output before constructing `ConsolidationResult`.

## ConsolidationEngine

The engine coordinates the workflow.

```python
from memory_on_steroids.consolidation.engine import ConsolidationEngine

engine = ConsolidationEngine(
    candidate_selector=selector,
    memory_grouper=grouper,
    consolidation_provider=provider,
)
```

Constructor:

```python
ConsolidationEngine(
    candidate_selector: CandidateSelector,
    memory_grouper: MemoryGrouper,
    consolidation_provider: ConsolidationProvider,
    event_emitter: EventEmitter | None = None,
)
```

The engine accepts the selector, grouper, and provider as dependencies. An optional `EventEmitter` can be supplied for observability. If an event emitter is supplied, it must be an `EventEmitter` instance.

### `consolidate()`

```python
batch = engine.consolidate(query: MemoryQuery | None = None)
```

The method performs these steps:

1. Emits `consolidation.started` when observability is enabled.
2. Selects candidates through `candidate_selector.select(query)`.
3. Emits `consolidation.candidates_selected`.
4. If there are no candidates, returns an empty batch and emits `consolidation.completed`.
5. Passes candidates to `memory_grouper.group()`.
6. Emits `consolidation.grouping_completed`.
7. Validates that every selected candidate ID appears exactly once across the groups and ungrouped IDs.
8. Maps each group of IDs back to the corresponding candidate `Memory` objects.
9. Calls `consolidation_provider.consolidate(group)` once for each group.
10. Checks that each provider call returns a `ConsolidationResult`.
11. Checks that each result's source IDs exactly match the IDs in the corresponding group.
12. Returns a `ConsolidationBatchResult` and emits `consolidation.completed`.

The engine rejects grouping output that contains duplicate IDs, omits selected candidates, or introduces unexpected IDs.

It also rejects provider output that is not a `ConsolidationResult` or whose provenance does not exactly match the group passed to the provider.

### Empty groups and ungrouped candidates

The threshold grouper reports isolated memories as ungrouped. The engine does not call the consolidation provider for ungrouped memories.

If the selector returns no candidates, the grouper and provider are not called. The engine returns:

```python
ConsolidationBatchResult(
    results=[],
    ungrouped_memory_ids=[],
)
```

### Error behavior

The engine catches exceptions raised during the consolidation operation, emits `consolidation.failed` when an event emitter is configured, and re-raises the original exception.

A provider failure stops the current engine call. If earlier groups were already processed, their returned `ConsolidationResult` objects are not persisted by the engine. However, side effects performed inside a custom provider cannot be rolled back by the engine.

The engine does not provide a transaction spanning provider calls or persistence. Applications that need atomic persistence must implement that behavior at the application or storage layer.

## Applying and persisting results

`ConsolidationApplier` persists one `ConsolidationResult` as a new semantic memory.

```python
from memory_on_steroids.consolidation.applier import ConsolidationApplier

applier = ConsolidationApplier(memory_store=store)
```

The constructor requires a `MemoryStore` instance.

### `apply()`

```python
consolidated_memory = applier.apply(
    consolidated_result=result,
    importance=0.8,
)
```

Arguments:

- `consolidated_result`: required `ConsolidationResult`.
- `importance`: importance assigned to the new semantic memory. Default: `0.8`. Must be finite and in `[0, 1]`; booleans are rejected.

The applier creates a `Memory` with:

- `content` copied from the consolidation result.
- `memory_type=MemoryType.SEMANTIC`.
- `importance` set from the method argument.
- `source="consolidation"`.
- Nested provenance metadata:

```python
{
    "consolidation": {
        "source_memory_ids": [...],
        "confidence": 0.9,
    }
}
```

The new memory is added to the configured store and returned.

The applier does not delete, modify, or mark the original episodic memories as inactive.

### Idempotency and duplicate prevention

Before adding a new semantic memory, the applier searches for existing semantic memories whose source is `"consolidation"`.

It reads the nested `consolidation.source_memory_ids` metadata and compares the source IDs as sets. Ordering does not matter.

If an existing consolidated memory has exactly the same source-ID set, the applier returns that existing memory instead of creating another one.

For example, these source lists are treated as the same set:

```python
["memory-1", "memory-2"]
["memory-2", "memory-1"]
```

This provides idempotency for repeated application of the same source group when the existing consolidated record is visible to the store search.

The duplicate check is based on exact source-ID set equality. A result built from `["memory-1", "memory-2", "memory-3"]` is not considered a duplicate of one built from `["memory-1", "memory-2"]`.

This is not a transactional uniqueness constraint. Concurrent calls can both perform the search before either inserts a record. Applications requiring concurrency-safe deduplication should enforce uniqueness at the database or application transaction layer.

### `get_consolidated_source_ids()`

```python
consolidated_ids = applier.get_consolidated_source_ids()
```

This method searches semantic memories with `source="consolidation"` and collects valid source IDs from their nested provenance metadata.

The returned set contains IDs of episodic source memories used in previous consolidations. It can be passed to `CandidateSelector` through `consolidated_source_ids_provider` to support optional exclusion.

Malformed or incomplete provenance metadata is skipped rather than treated as a valid source-ID record.

## End-to-end example

The following example wires the selector, similarity provider, grouper, provider, engine, and applier together.

```python
from memory_on_steroids.consolidation.applier import ConsolidationApplier
from memory_on_steroids.consolidation.base import ConsolidationProvider
from memory_on_steroids.consolidation.candidate_selector import CandidateSelector
from memory_on_steroids.consolidation.engine import ConsolidationEngine
from memory_on_steroids.consolidation.similarity import SimilarityProvider
from memory_on_steroids.consolidation.threshold_grouper import (
    ThresholdMemoryGrouper,
)
from memory_on_steroids.models import ConsolidationResult, Memory
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


class ExampleSimilarityProvider(SimilarityProvider):
    def similarity(self, memory_a: Memory, memory_b: Memory) -> float:
        pair = {memory_a.content, memory_b.content}

        if pair == {"User prefers Python.", "User is building an AI agent."}:
            return 0.92

        return 0.1


class ExampleConsolidationProvider(ConsolidationProvider):
    def consolidate(self, memories: list[Memory]) -> ConsolidationResult:
        return ConsolidationResult(
            content="The user prefers Python and is building an AI agent.",
            source_memory_ids=[memory.id for memory in memories],
            confidence=0.95,
        )


store = InMemoryStore()

memory_a = Memory(
    content="User prefers Python.",
    memory_type=MemoryType.EPISODIC,
)
memory_b = Memory(
    content="User is building an AI agent.",
    memory_type=MemoryType.EPISODIC,
)
memory_c = Memory(
    content="User uses PostgreSQL.",
    memory_type=MemoryType.EPISODIC,
)

for memory in (memory_a, memory_b, memory_c):
    store.add(memory)

applier = ConsolidationApplier(memory_store=store)

selector = CandidateSelector(
    store=store,
    consolidated_source_ids_provider=applier.get_consolidated_source_ids,
)

grouper = ThresholdMemoryGrouper(
    similarity_provider=ExampleSimilarityProvider(),
    threshold=0.8,
)

engine = ConsolidationEngine(
    candidate_selector=selector,
    memory_grouper=grouper,
    consolidation_provider=ExampleConsolidationProvider(),
)

batch = engine.consolidate()

for result in batch.results:
    consolidated_memory = applier.apply(result)
    print(consolidated_memory.content)

print("Ungrouped IDs:", batch.ungrouped_memory_ids)

# Optional: exclude episodic memories already represented by a
# persisted consolidation.
remaining_candidates = selector.select(exclude_consolidated=True)
```

Expected behavior:

- The first two memories form a group because their similarity is above the threshold.
- The third memory is ungrouped.
- The provider creates one `ConsolidationResult` for the two-memory group.
- The applier stores one semantic memory with provenance metadata.
- The original episodic memories remain in the store.
- A later explicit call to `selector.select(exclude_consolidated=True)` can exclude source memories already represented by a consolidation.

The example provider uses fixed demonstration logic. Replace it with a real knowledge-extraction or summarization implementation for production use.

## Observability

When an `EventEmitter` is configured, `ConsolidationEngine` emits these events:

| Event | When emitted | Metadata |
| --- | --- | --- |
| `consolidation.started` | At the start of a run. | Empty metadata. |
| `consolidation.candidates_selected` | After candidate selection. | `candidate_count` |
| `consolidation.grouping_completed` | After grouping. | `group_count`, `ungrouped_count` |
| `consolidation.completed` | After a successful run, including an empty-candidate run. | `candidate_count`, `group_count`, `ungrouped_count`, `result_count`, `duration_ms` |
| `consolidation.failed` | When an exception escapes the run. | `error_type`, `duration_ms` |

The completion event reports the number of generated `ConsolidationResult` objects. It does not report the number of persisted semantic memories because persistence is not part of the engine.

The applier does not emit consolidation events in the current implementation.

See [Observability](observability.md) for the event and observer contracts.

## Design considerations and limitations

### Consolidation quality depends on the provider

The engine validates structure and provenance, not factual correctness. It cannot determine whether a generated statement is faithful to the source memories.

A production provider should:

- Preserve source-supported facts.
- Avoid inventing details.
- Retain important qualifiers, dates, and entities.
- Represent contradictions or uncertainty instead of silently resolving them.
- Include every source memory ID passed to it.
- Return a confidence value whose meaning is documented by the provider.

The `confidence` field is provider-supplied metadata. The engine does not calibrate or independently verify it.

### Grouping is transitive

`ThresholdMemoryGrouper` uses connected components. A chain of pairwise similarities can place two weakly similar endpoints in the same group. If this is undesirable, use a custom `MemoryGrouper` with stricter cluster constraints.

### Pairwise grouping cost

The threshold grouper compares every candidate pair. For \(n\) candidates, the number of pairwise comparisons is:

\[
\frac{n(n-1)}{2}
\]

For large candidate sets, consider filtering candidates more narrowly or implementing a more scalable `MemoryGrouper`.

### No automatic source exclusion in engine

The selector supports `exclude_consolidated=True`, but the engine calls `select(query)` without enabling that option. Repeated consolidation workflows must explicitly manage exclusion if they do not want to reconsider source memories that have already been consolidated.

### No deletion or replacement

The current applier adds a semantic memory and preserves all source episodic memories. It does not implement archival, deletion, compaction, or source-record replacement.

### Provenance validation boundary

The engine verifies that a provider returns exactly the IDs of the memories passed to it. The applier records those IDs. The implementation does not perform a separate check that every source ID still exists in the store at apply time.

### Idempotency and concurrency

The applier's exact-set duplicate check helps avoid duplicate records in sequential workflows. It is not a substitute for a transactional uniqueness constraint under concurrent writes.

### Persistence depends on the configured store

`ConsolidationApplier` writes through the supplied `MemoryStore`. With `InMemoryStore`, the new semantic record is process-local and is not durable across restarts. A persistent custom `MemoryStore` is needed for durable records.

## Related documentation

- [Storage](storage.md): memory-record storage and the `MemoryStore` interface.
- [Retrieval](retrieval.md): retrieving and ranking stored memories.
- [Memory lifecycle](../concepts/memory-lifecycle.md): lifecycle scoring and memory persistence policy.
- [Adaptive learning](adaptive-learning.md): adaptive lifecycle behavior.
- [Observability](observability.md): event emission and observer behavior.
- [Evaluation guide](../guides/evaluation.md): evaluating retrieval quality.
