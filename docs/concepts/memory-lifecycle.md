# Memory Lifecycle

## 1. Purpose

An agent's memory is not a static collection of text. Information is created, classified, stored, retrieved, reused, revised, consolidated, and sometimes deleted.

This sequence is commonly described as the **memory lifecycle**.

Memory on Steroids provides components for several parts of this lifecycle, especially storage, retrieval, lifecycle scoring, adaptive prioritization, and consolidation. Other stages, such as deciding what to remember, extracting information from a conversation, validating facts, and deciding when to delete a record, remain responsibilities of the application.

This document explains the lifecycle as an architectural model and distinguishes it from the functionality implemented by the current package.

## 2. Lifecycle overview

A useful conceptual lifecycle is:

<CodeBlock language="mermaid" editable>
flowchart TD
    A["Observation / Interaction"]
    B["Extraction and Validation"]
    C["Classification"]
    D["Store Memory"]
    E["Retrieve Candidates"]
    F["Rank and Score"]
    G["Use Memory in Agent Task"]
    H["Collect Feedback"]
    I["Update / Consolidate"]
    J["Review, Supersede, or Delete"]

    A --> B --> C --> D
    D --> E --> F --> G
    G --> H --> I
    I --> D
    D --> J
    H --> F
</CodeBlock>

This is a conceptual workflow, not a pipeline that the library executes automatically. An application may skip, repeat, or reorder stages depending on its architecture.

For example, a simple application may create a memory directly from user input and store it without an LLM extraction step. A more sophisticated agent may validate information, attach provenance, and decide whether to create a new memory or update an existing one.

### Lifecycle stages and package support

| Stage | Responsibility | Current package support |
|---|---|---|
| Observation | Receive user input, tool results, or environment events | External application |
| Extraction | Identify information worth retaining | External application |
| Validation | Check accuracy, source, and confidence | External application |
| Classification | Select working, episodic, semantic, or procedural type | `MemoryType` enum; application chooses the type |
| Storage | Persist a memory record | `MemoryStore` abstraction and `InMemoryStore` |
| Retrieval | Select candidate memories | `RetrievalEngine` |
| Ranking | Order candidates by relevance and other signals | Rankers, lifecycle engine, and `RankFusion` |
| Use | Supply retrieved context to an agent | External application |
| Feedback | Capture usefulness feedback | `AdaptiveFeedback` and adaptive-learning components |
| Consolidation | Derive a representation from related memories | Consolidation interfaces and engine |
| Update | Modify a stored memory | `Memory.update()` and `MemoryStore.update()` |
| Deletion | Remove a stored record | `MemoryStore.delete()` |
| Archival / unlearning | Apply broader retention and deletion policies | Application responsibility |

## 3. Memory creation and extraction

The lifecycle begins when an application observes information that may be useful later.

Possible sources include:

- User messages.
- Agent reasoning outcomes.
- Tool results.
- External documents.
- Task outcomes.
- Human feedback.
- System observations.

Not every observation should become a memory. A memory extraction policy should determine whether information is durable, useful, sufficiently reliable, and appropriate to retain.

### 3.1 What makes information worth retaining?

A practical extraction policy may consider:

- **Future utility:** Is the information likely to help with a later task?
- **Specificity:** Does it contain a concrete fact, event, preference, or procedure?
- **Reliability:** Is it verified, directly observed, or merely inferred?
- **Novelty:** Is it already represented by an existing memory?
- **Scope:** Does it apply to one task, one project, one user, or a broader domain?
- **Sensitivity:** Is it appropriate and permitted to retain?
- **Expiry:** Is it temporary or time-bounded?

These are application-level decisions. Memory on Steroids does not include a general-purpose automatic extraction or privacy-classification pipeline.

### 3.2 Creating a Memory

A `Memory` record is the package's core data model.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType

memory = Memory(
    content="The staging environment uses PostgreSQL.",
    memory_type=MemoryType.SEMANTIC,
    importance=0.9,
    source="verified-project-configuration",
    metadata={
        "project": "agent-platform",
        "verification": "configuration-file",
    },
)
```

The record includes content, memory type, importance, access information, timestamps, an optional decay rate, source, and metadata.

The application supplies the content and classification. The package validates the `Memory` model's fields, but it does not independently verify the truth of the content.

### 3.3 Provenance

Provenance records where a memory came from or how it was derived.

Useful provenance information may include:

- Source system or document.
- Conversation or task identifier.
- Observation timestamp.
- Verification status.
- Source memory IDs for derived memories.
- Confidence or review status.

The `source` and `metadata` fields can carry application-defined provenance. Consolidation also records source-memory identifiers in its result metadata.

Provenance becomes especially important when facts are corrected, memories are consolidated, or deletion needs to propagate to derived information.

## 4. Classification

Memory on Steroids defines four memory categories:

| Type | Role | Example |
|---|---|---|
| `WORKING` | Active task context | Current task constraints |
| `EPISODIC` | Particular experience or event | A previous failed deployment |
| `SEMANTIC` | Fact or generalized knowledge | A confirmed database configuration |
| `PROCEDURAL` | Method or reusable instruction | A validated deployment checklist |

Classification should reflect the role of the information, not just its subject.

For example, information about a deployment can be represented as:
- A working memory describing the current deployment task.
- An episodic memory describing a specific previous failure.
- A semantic memory describing a verified environment requirement.
- A procedural memory describing a validated deployment step.

The `MemoryType` enum does not automatically enforce a complete lifecycle policy for each category. The current lifecycle engine does, however, treat semantic and procedural memories as persistent by default under a specific condition described below.

See [Memory types](memory-types.md) for classification guidance.

## 5. Storage and persistence

After a memory is created and classified, the application can add it to a memory store.

```python
from memory_on_steroids.storage import InMemoryStore

store = InMemoryStore()
store.add(memory)
```

The package defines the `MemoryStore` abstraction with operations for:

- Adding a memory.
- Getting a memory by ID.
- Updating a memory.
- Deleting a memory.
- Listing memories.
- Searching memories using `MemoryQuery`.

`InMemoryStore` is the built-in memory-record implementation. It stores records in process memory and does not persist them across application restarts.

### 5.1 Defensive copies

`InMemoryStore` returns deep copies from read operations. Mutating an object returned by `get()`, `list()`, or `search()` does not directly mutate the stored record.

To persist an update, pass the modified memory back to the store:

```python
retrieved = store.get(memory.id)

if retrieved is not None:
    retrieved.update(
        content="The staging environment uses PostgreSQL 17."
    )
    store.update(retrieved)
```

### 5.2 Memory-record persistence versus adaptive-state persistence

The package also includes in-memory, JSON, and SQLite backends for adaptive model state.

These backends persist learned adaptive models. They are not built-in JSON or SQLite backends for ordinary `Memory` records.

An application that needs durable memory records must implement or integrate a persistent `MemoryStore` backend.

See [Storage](../core/storage.md) and [Custom storage backend](../guides/custom-storage-backend.md).

## 6. Retrieval

Stored information becomes useful when the agent can find it at the right time.

The retrieval stage begins with a query and a candidate set. The package's `RetrievalEngine` coordinates structured filtering, rankers, optional lifecycle scoring, rank fusion, and pagination.

```python
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine

retrieval = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)

results = retrieval.retrieve(
    query="staging deployment database configuration",
    limit=5,
)
```

### 6.1 Candidate filtering

`RetrievalEngine` accepts structured filters including:

- `memory_type`
- `source`
- `metadata`
- `created_after`
- `created_before`

These filters are represented through `MemoryQuery` and delegated to the store.

The query string is passed to rankers. The built-in `InMemoryStore.search()` does not perform text or semantic matching on the query string; it applies the structured filters.

### 6.2 Ranking

A ranker orders candidate memories according to a particular signal.

The package includes:

- `BM25Ranker` for lexical relevance.
- `SemanticRanker` for embedding-based cosine similarity, using an injected `EmbeddingProvider`.
- `RankFusion` for combining ranked lists using weighted Reciprocal Rank Fusion.

The library does not bundle a concrete embedding model or provider.

### 6.3 Pagination

`RetrievalEngine` applies `offset` and `limit` after ranking and fusion. The built-in store's `search()` method does not implement pagination itself.

### 6.4 Retrieval is not the same as lifecycle scoring

A memory can be highly relevant to the current query but old. Another memory can have a high lifecycle score but be irrelevant to the current query.

These are different signals:
- Relevance estimates how well a memory matches the current query.
- Lifecycle scoring estimates its priority under the configured lifecycle policy.

The retrieval engine can combine ranking lists, including lifecycle ranking, through `RankFusion`.

See [Retrieval](../core/retrieval.md) and [Ranking](../core/ranking.md).

## 7. Lifecycle scoring and decay

A memory's priority can change over time. Lifecycle scoring provides a signal that can account for temporal information and memory-related properties.

The package supports three strategy identifiers:

- `DecayStrategy.EXPONENTIAL`
- `DecayStrategy.HYBRID`
- `DecayStrategy.ADAPTIVE`

The exponential and hybrid strategies are registered by `LifecycleEngine`. Adaptive scoring requires an `AdaptiveStrategy` instance to be injected.

### 7.1 Configuration

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.types import DecayStrategy

config = MemoryConfig(
    decay_strategy=DecayStrategy.HYBRID,
    default_decay_rate=0.1,
    enable_decay=True,
)

lifecycle = LifecycleEngine(config=config)
```

`MemoryConfig` defines:
- `decay_strategy`: strategy used for lifecycle scoring.
- `default_decay_rate`: default non-negative decay rate.
- `enable_decay`: global switch for lifecycle scoring.

A memory can provide its own optional `decay_rate`. When present, this per-memory value takes precedence over the configured default for memories subject to decay.

### 7.2 Exponential decay

The exponential strategy uses memory age and an effective decay rate to produce a decreasing lifecycle score.

Its general mathematical form is:

\[
S_{\text{exp}} = e^{-\lambda t}
\]

where:
- \(S_{\text{exp}}\) is the lifecycle score.
- \(\lambda\) is the effective decay rate.
- \(t\) is the age measure used by the strategy.

A higher decay rate reduces the score more quickly as age increases. A rate of zero produces a score of one.

The exact implementation should be consulted when choosing parameters for a production retention policy. Lifecycle scores are ranking signals, not deletion thresholds.

### 7.3 Hybrid decay

The hybrid strategy combines creation age, time since last access, importance, and access frequency.

It first calculates two temporal signals:

\[
C = e^{-\lambda (0.4)a_c}
\]

\[
A = e^{-\lambda (0.6)a_a}
\]

where:
- \(a_c\) is age in days since creation.
- \(a_a\) is age in days since last access, or creation if the memory has never been accessed.
- \(\lambda\) is the effective decay rate.

The temporal score is:

\[
T = 0.4C + 0.6A
\]

Access frequency is normalized using a saturation constant of five:

\[
F = \frac{n}{n+5}
\]

where \(n\) is the memory's access count.

Importance and normalized access frequency form a bounded protection term:

\[
P = 0.8(0.6I + 0.4F)
\]

where \(I\) is the memory's importance.

The final hybrid score is:

\[
S_{\text{hybrid}} = T + (1-T)P
\]

This allows importance and access frequency to protect part of the lifecycle score that would otherwise be lost through temporal decay.

### 7.4 Adaptive lifecycle scoring

Adaptive scoring uses an injected `AdaptiveStrategy` and agent-specific adaptive model state.

```python
from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.types import DecayStrategy

adaptive_strategy = AdaptiveStrategy(
    state_store=InMemoryAdaptiveStateStore(),
)

lifecycle = LifecycleEngine(
    config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
    adaptive_strategy=adaptive_strategy,
)
```

The adaptive strategy uses extracted lifecycle features and the model associated with the supplied agent identifier. It uses a baseline model until the agent's learned model reaches the configured minimum sample count.

Adaptive scoring is not query-specific semantic relevance. Query relevance remains the responsibility of retrieval rankers.

### 7.5 Persistent-by-default memory types

The current `LifecycleEngine` treats semantic and procedural memories as persistent by default when `memory.decay_rate` is `None`.

| Memory type | No per-memory decay rate | Explicit per-memory decay rate |
|---|---|---|
| Working | Configured strategy and default rate | Configured strategy and memory rate |
| Episodic | Configured strategy and default rate | Configured strategy and memory rate |
| Semantic | Score `1.0` | Configured strategy and memory rate |
| Procedural | Score `1.0` | Configured strategy and memory rate |

When `enable_decay=False`, the lifecycle engine returns `1.0` for all memory types.

This policy does not establish that semantic facts or procedures remain valid forever. It only determines the default lifecycle score. Applications still need fact verification, procedure review, and update policies.

### 7.6 Decay is not deletion

A lifecycle score does not remove a record from storage.

A low score can make a memory less prominent in a fused retrieval ranking. It does not:
- Delete the memory.
- Archive the memory.
- Mark it as false.
- Remove derived memories.
- Guarantee that the memory will never be retrieved.

Deletion and archival require separate policies and operations.

## 8. Feedback and adaptive learning

Feedback can help an agent learn which memories are useful in its application context.

Memory on Steroids provides an adaptive learning subsystem that connects feedback, feature extraction, model updates, and adaptive-state persistence.

The main components are:

- `AdaptiveFeedback`
- `AdaptiveFeatureExtractor`
- `AdaptiveLearner`
- `AdaptiveLearningCoordinator`
- `AdaptiveStateStore`
- `AdaptiveStrategy`

The feature set includes:
- `creation_age`
- `last_access_age`
- `importance`
- `access_frequency`

The adaptive model estimates lifecycle priority from these features. It does not currently learn query-specific semantic relevance.

### 8.1 Feedback quality

Feedback should represent meaningful evidence of usefulness.

Potential sources include:
- Explicit user feedback.
- Human evaluation.
- Agent or task outcomes.
- Application-defined evaluation signals.

The application should not treat retrieval or exposure alone as proof that a memory was useful.

### 8.2 Learning workflow

A simplified workflow is:

<CodeBlock language="mermaid" editable>
flowchart TD
    M["Memory and lifecycle context"]
    F["Feedback observation"]
    X["Feature extraction"]
    L["Adaptive learner"]
    S["Save agent-specific model state"]
    A["Adaptive lifecycle strategy"]
    R["Future lifecycle score"]

    M --> X
    F --> L
    X --> L
    L --> S --> A --> R
</CodeBlock>

`AdaptiveLearningCoordinator` coordinates the learning update and saves the resulting model to an `AdaptiveStateStore`.

The adaptive state backends are:
- `InMemoryAdaptiveStateStore`
- `JSONAdaptiveStateStore`
- `SQLiteAdaptiveStateStore`

These store adaptive model state, not the ordinary memory records.

See [Adaptive learning](../core/adaptive-learning.md) for the detailed API and learning behaviour.

## 9. Consolidation

As an agent accumulates memories, it may retain multiple records about related events or facts. Consolidation can produce a more compact or generalized representation from a group of source memories.

A conceptual example:

1. Several episodic memories describe deployment failures.
2. A candidate selector chooses relevant records.
3. A grouper identifies related memories.
4. A consolidation provider generates a candidate summary or generalization.
5. The engine validates the result and its source-memory identifiers.
6. The applier stores the result as a semantic memory.

### 9.1 Package components

The consolidation subsystem separates responsibilities:

- `CandidateSelector` selects candidate memories.
- `MemoryGrouper` groups related candidates.
- `SimilarityProvider` supplies pairwise similarity.
- `ConsolidationProvider` generates a consolidated result.
- `ConsolidationEngine` orchestrates selection, grouping, and provider calls.
- `ConsolidationApplier` applies a result to the memory store.

The application supplies the provider and similarity implementation. The package does not bundle an LLM consolidation provider.

### 9.2 Provenance

`ConsolidationResult` includes source memory IDs and confidence. `ConsolidationApplier` stores source IDs and confidence in the consolidated memory's metadata.

The current applier creates a semantic memory with source `"consolidation"`. It does not delete the original source memories.

This separation is important: a derived memory should not silently erase the evidence from which it was produced.

### 9.3 Consolidation is not contradiction resolution

Grouping similar memories does not automatically resolve contradictory facts. Applications need explicit logic for source authority, timestamps, confidence, and supersession.

See [Consolidation](../core/consolidation.md).

## 10. Updating and superseding memories

Information can change. A memory may need correction, refinement, or replacement.

The `Memory` model provides an `update()` method, and the store provides `update()` to persist the modified record.

```python
retrieved = store.get(memory_id)

if retrieved is not None:
    retrieved.update(
        content="The project uses PostgreSQL 17.",
        metadata={
            "project": "agent-platform",
            "verification": "checked-2026-12-30",
        },
    )
    store.update(retrieved)
```

In the current model, passing new metadata replaces the existing metadata rather than merging it. If metadata must be preserved, construct the complete updated mapping before calling `update()`.

### 10.1 Update versus supersession

An in-place update is appropriate when the record itself is being corrected or refreshed.

Supersession is useful when the previous statement remains important as historical context but should no longer be treated as current.

For example:
- Previous memory: “The service uses PostgreSQL 15.”
- New memory: “The service migrated to PostgreSQL 17.”

The application may retain both records and mark the first as superseded through metadata or a domain-specific relationship.

The current package does not provide a dedicated contradiction-resolution or supersession engine. Applications must define those semantics.

## 11. Forgetting and deletion

Forgetting is broader than lowering a memory's lifecycle score.

A complete forgetting policy may need to consider:
- The original memory record.
- Derived consolidated memories.
- Search indexes and caches.
- External persistent storage.
- Adaptive state or other learned representations.
- Copies held by downstream applications.

The `MemoryStore` interface includes `delete(memory_id)`, and `InMemoryStore` implements it.

```python
deleted = store.delete(memory_id)

if deleted:
    print("Memory deleted.")
else:
    print("Memory was not found.")
```

This removes a record from the store implementation. It does not automatically discover or remove derived memories, external indexes, backups, or other copies.

### 11.1 Controlled forgetting

A production application should define:
1. Which actor is authorized to request deletion.
2. How the target memory is identified.
3. Whether derived memories depend on it.
4. Which indexes and caches must be updated.
5. How deletion is verified.
6. Whether an audit record is required.
7. What legal or operational retention requirements apply.

The current package provides storage-level deletion, not a complete unlearning system.

## 12. Lifecycle responsibilities by component

| Component | Lifecycle responsibility |
|---|---|
| `Memory` | Represents a memory record and its fields |
| `MemoryType` | Identifies the memory category |
| `MemoryQuery` | Represents structured search criteria |
| `MemoryStore` | Defines record CRUD and search operations |
| `InMemoryStore` | Provides in-process memory-record storage |
| `RetrievalEngine` | Coordinates filtering, ranking, lifecycle scoring, fusion, and pagination |
| `MemoryRanker` | Defines a ranking interface |
| `BM25Ranker` | Lexical relevance ranking |
| `SemanticRanker` | Embedding-based relevance ranking |
| `RankFusion` | Combines ranking lists |
| `LifecycleEngine` | Selects and executes lifecycle scoring strategy |
| `AdaptiveLearningCoordinator` | Updates adaptive model state from feedback |
| `AdaptiveStrategy` | Uses adaptive state for lifecycle scoring |
| `ConsolidationEngine` | Orchestrates candidate selection, grouping, and provider calls |
| `ConsolidationApplier` | Stores a consolidated semantic memory with provenance |

## 13. Design recommendations

The following recommendations apply when building an application around the library.

### 13.1 Separate extraction from storage

Do not make the storage layer responsible for deciding what a conversation means. Keep extraction and validation in an application-level component.

### 13.2 Keep provenance with derived knowledge

A generalized fact should retain enough information to trace the evidence from which it was derived.

### 13.3 Separate relevance and retention

Do not use a lifecycle score as a substitute for query relevance. Evaluate both signals and their combination.

### 13.4 Make feedback explicit

Define what counts as useful feedback and avoid treating exposure as a positive signal.

### 13.5 Use type-aware policies deliberately

Memory types can guide policy, but do not assume that every memory of a category has the same lifetime. A semantic memory can be time-sensitive, and an episodic memory can remain important for years.

### 13.6 Make deletion a first-class workflow

If an application promises complete deletion, it must account for derived records, indexes, caches, and persistent copies. A call to `MemoryStore.delete()` alone may not satisfy that requirement.

### 13.7 Evaluate lifecycle policies empirically

Use representative tasks and labelled relevance judgments. Compare retrieval quality with and without lifecycle scoring, and measure whether the combined ranking improves the outcomes the application cares about.

See [Evaluation](../core/evaluation.md) and [Evaluation guide](../guides/evaluation.md).

## 14. What is implemented versus what remains application-level

| Capability | Current status |
|---|---|
| Memory record model | Implemented |
| Four memory type identifiers | Implemented |
| Automatic extraction from conversations | Not implemented |
| Automatic classification | Not implemented |
| In-memory memory-record storage | Implemented |
| Built-in durable memory-record backend | Not included |
| Structured memory filtering | Implemented through store query |
| Lexical ranking | Implemented |
| Semantic ranking interface | Implemented; provider supplied by application |
| Lifecycle scoring | Implemented |
| Feedback-driven adaptive lifecycle scoring | Implemented |
| Consolidation orchestration | Implemented; provider supplied by application |
| Consolidation provenance metadata | Implemented |
| Automatic contradiction resolution | Not implemented |
| Automatic supersession | Not implemented |
| Store-level deletion | Implemented |
| End-to-end unlearning | Not implemented |
| Agent planning and tool execution | External agent responsibility |

## 15. Summary

The memory lifecycle describes how information moves from an observation to a managed memory record and how it can be retrieved, prioritized, updated, consolidated, or deleted.

Memory on Steroids currently provides a modular foundation for several important lifecycle operations:

- Typed memory records.
- Storage abstractions and in-memory record storage.
- Structured filtering and retrieval.
- Lexical and embedding-based ranking interfaces.
- Lifecycle scoring with exponential, hybrid, and adaptive strategies.
- Feedback-driven adaptive prioritization.
- Consolidation orchestration and provenance.
- Record updates and deletion through the storage interface.

The application remains responsible for deciding what to remember, validating information, classifying records, supplying LLM and embedding providers, resolving contradictions, and implementing complete retention and unlearning policies.

The central architectural principle is to keep these responsibilities explicit. A memory's relevance, lifecycle priority, validity, provenance, and deletion status are related, but they are not interchangeable.

## 16. Related documentation

- [Introduction](introduction.md)
- [Memory types](memory-types.md)
- [CoALA architecture](coala-architecture.md)
- [Software architecture](../ARCHITECTURE.md)
- [Core storage](../core/storage.md)
- [Retrieval](../core/retrieval.md)
- [Ranking](../core/ranking.md)
- [Adaptive learning](../core/adaptive-learning.md)
- [Consolidation](../core/consolidation.md)
- [Evaluation](../core/evaluation.md)
- [Custom storage backend](../guides/custom-storage-backend.md)
- [Agent integration](../guides/agent-integration.md)

## 17. References

1. Sumers, T. R., Yao, S., Narasimhan, K., and Griffiths, T. L. (2023). *Cognitive Architectures for Language Agents.* https://arxiv.org/abs/2309.02427
2. Park, J. S., et al. (2023). *Generative Agents: Interactive Simulacra of Human Behavior.* https://arxiv.org/abs/2304.03442
