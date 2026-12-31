# Software Architecture

This document describes the architecture implemented by **Memory on Steroids**. It is intended for contributors, integrators, and maintainers who need to understand the responsibilities of each subsystem, the direction of data flow, and the boundaries that should be preserved when extending the library.

Memory on Steroids is a framework-agnostic Python library for managing agent memory. It provides memory models, storage abstractions, retrieval and ranking, lifecycle scoring, adaptive lifecycle learning, consolidation orchestration, evaluation, and observability. It is not an agent runtime: it does not execute an agent loop, call an LLM, manage tools, or prescribe a particular orchestration framework.

> **Implementation note:** This document describes the current implementation, not every capability that may appear on the roadmap. Public method signatures and validation behaviour in source code and tests remain authoritative.

## 1. Architectural goals

The architecture is guided by the following goals:

1. **Separation of concerns.** Memory representation, storage, retrieval, lifecycle scoring, adaptive learning, and consolidation have distinct responsibilities.
2. **Framework independence.** Core components do not require LangChain, LangGraph, Semantic Kernel, an LLM provider, or a specific agent framework.
3. **Replaceable dependencies.** Interfaces such as `MemoryStore`, `MemoryRanker`, `EmbeddingProvider`, `LifecycleStrategy`, and `AdaptiveStateStore` provide extension points.
4. **Explicit state boundaries.** Memory records and adaptive model state are different kinds of state and use separate storage abstractions.
5. **Deterministic core behaviour.** Core operations can be tested without network access or a hosted model provider.
6. **Typed contracts.** Shared models and enums make the meaning of memory records, queries, feedback, and results explicit.

## 2. System context

An application or agent owns the execution loop and decides when to create, retrieve, update, consolidate, or evaluate memories. Memory on Steroids supplies the memory-management components used by that application.

```mermaid
flowchart TB
    APP[Application or Agent]
    MOS[Memory on Steroids]
    LLM[Optional LLM or Embedding Provider]
    DB[Application-provided Infrastructure]

    APP -->|create, retrieve, update| MOS
    MOS -->|rank or consolidate through supplied interfaces| LLM
    MOS -->|custom storage or adaptive state backend| DB
    MOS -->|memory results and scores| APP
```

The LLM/embedding provider and external infrastructure are optional integration dependencies. The library does not bundle a concrete embedding model or an LLM-backed consolidation provider. Applications provide implementations when they need those capabilities.

## 3. High-level architecture

The major runtime areas are shown below. The diagram is a responsibility map, not a claim that every component calls every other component directly.

```mermaid
flowchart TB
    subgraph PublicModels[Models and Shared Types]
        MEM[Memory]
        QUERY[MemoryQuery]
        FEEDBACK[AdaptiveFeedback]
        RESULT[ConsolidationResult]
        ENUMS[MemoryType / DecayStrategy / FeedbackSource]
    end

    subgraph Core[Core Memory Management]
        STORE[MemoryStore]
        RET[RetrievalEngine]
        LIFE[LifecycleEngine]
        CONS[ConsolidationEngine]
        APPLY[ConsolidationApplier]
    end

    subgraph Retrieval[Retrieval Components]
        RANK[BM25Ranker / SemanticRanker / Custom Rankers]
        FUSION[RankFusion]
        EMB[EmbeddingProvider Interface]
    end

    subgraph Adaptive[Adaptive Lifecycle Learning]
        COORD[AdaptiveLearningCoordinator]
        LEARN[Online Learner and Feature Extractor]
        ASTORE[AdaptiveStateStore]
    end

    OBS[EventEmitter and ObservabilityEvent]
    EVAL[RetrievalEvaluator and Metrics]

    MEM --> STORE
    QUERY --> RET
    STORE --> RET
    RET --> RANK
    RANK --> FUSION
    EMB -. supplied to .-> RANK
    RET --> LIFE
    LIFE --> COORD
    COORD --> LEARN
    COORD --> ASTORE
    STORE --> CONS
    CONS --> APPLY
    APPLY --> STORE
    RET --> EVAL
    Core -. optional events .-> OBS
    Adaptive -. optional events .-> OBS
```

## 4. Package structure and responsibilities

```text
src/memory_on_steroids/
├── adaptive/
│   ├── coordinator.py
│   ├── features.py
│   ├── learner.py
│   ├── strategy.py
│   └── state/
│       ├── base.py
│       ├── in_memory.py
│       ├── json.py
│       └── sqlite.py
├── consolidation/
│   ├── applier.py
│   ├── base.py
│   ├── batch.py
│   ├── candidate_selector.py
│   ├── engine.py
│   ├── grouping.py
│   ├── lifecycle.py
│   ├── models.py
│   ├── similarity.py
│   └── threshold_grouper.py
├── evaluation/
│   ├── evaluator.py
│   ├── metrics.py
│   └── models.py
├── lifecycle/
│   ├── base.py
│   ├── engine.py
│   └── strategies/
├── models/
├── observability/
├── retrieval/
├── storage/
├── types/
└── config.py
```

### 4.1 `models/`

Defines the library's principal data structures:

- `Memory`: a memory record, including content, type, importance, timestamps, access information, optional decay rate, source, and metadata.
- `MemoryQuery`: structured query and filter parameters used by storage and retrieval.
- `AdaptiveFeedback` and `AdaptiveModel`: feedback and learned adaptive-model state.
- `ConsolidationResult`: proposed consolidated content and the identifiers of its source memories.

Models validate their own invariants. They should not depend on a particular database, vector store, agent framework, or hosted model.

### 4.2 `types/`

Contains shared enums used across subsystems, including `MemoryType`, `DecayStrategy`, and `FeedbackSource`. Use these shared types rather than introducing parallel string conventions.

### 4.3 `storage/`

Defines `MemoryStore`, the abstraction for memory-record operations, and `InMemoryStore`, the currently included memory-record backend. The store supports add, get, update, delete, list, and structured filtering through `MemoryQuery`.

`InMemoryStore` is process-local and does not persist memory records across restarts. It returns defensive deep copies, so changing an object returned by `get`, `list`, or `search` does not mutate the stored record. Call `update()` with the modified `Memory` object to persist the change within the store.

### 4.4 `retrieval/`

Contains retrieval orchestration and ranking components:

- `RetrievalEngine` coordinates candidate filtering, rankers, optional lifecycle scoring, rank fusion, and final pagination.
- `MemoryRanker` defines the ranking interface.
- `BM25Ranker` provides lexical ranking.
- `SemanticRanker` uses an application-supplied `EmbeddingProvider` and cosine similarity.
- `RankFusion` combines ranked lists using weighted reciprocal rank fusion.
- `EmbeddingProvider` defines the embedding integration contract; it does not provide a concrete embedding model.

### 4.5 `lifecycle/`

Contains lifecycle scoring abstractions and the `LifecycleEngine`. The engine selects an exponential, hybrid, or injected adaptive strategy based on `MemoryConfig`. Semantic and procedural memories are treated as persistent by default when their individual `decay_rate` is not set. A per-memory decay rate overrides the configured default for memories to which decay applies.

### 4.6 `adaptive/`

Contains feature extraction, the online learner, adaptive strategy, and learning coordinator. The adaptive subsystem learns lifecycle-priority weights from feedback. It does not independently decide what an agent should remember, and its features are lifecycle-oriented rather than query-specific relevance features.

### 4.7 `adaptive/state/`

Defines `AdaptiveStateStore` and its in-memory, JSON, and SQLite implementations. These backends persist adaptive model state. They do **not** persist the memory records held by `InMemoryStore`.

### 4.8 `consolidation/`

Contains candidate selection, similarity and grouping abstractions, consolidation orchestration, result models, and application of consolidation results. The engine coordinates the process and validates provider output. The applier writes a consolidated semantic memory to the configured memory store. Consolidation does not automatically delete source memories.

### 4.9 `evaluation/`

Contains evaluation dataset models, `RetrievalEvaluator`, and retrieval metrics including precision at k, recall at k, NDCG at k, and reciprocal rank. Evaluation operates against a retrieval engine supplied by the application.

### 4.10 `observability/`

Defines `ObservabilityEvent`, the observer interface, and `EventEmitter`. Components can emit structured events through an optional emitter. Observer failures are isolated by the emitter and logged rather than being allowed to interrupt the core operation.

### 4.11 `config.py`

Defines `MemoryConfig`, which holds lifecycle configuration such as the selected decay strategy, default decay rate, and whether decay is enabled.

## 5. Core data flow

### 5.1 Creating and storing a memory

The application constructs a `Memory` and passes it to a `MemoryStore` implementation. The storage abstraction owns record operations; it does not decide how an agent uses the memory or which LLM generated its content.

```mermaid
sequenceDiagram
    participant App as Application
    participant Model as Memory
    participant Store as MemoryStore
    App->>Model: Construct memory record
    App->>Store: add(memory)
    Store->>Store: Validate identifier and store record
    Store-->>App: Complete operation
```

For `InMemoryStore`, the record is held in a process-local dictionary. Duplicate identifiers raise `ValueError`; retrieving a missing identifier returns `None`; updating a missing identifier raises `KeyError`; deleting returns a boolean indicating whether a record was removed.

### 5.2 Retrieval pipeline

`RetrievalEngine.retrieve()` coordinates retrieval. Its logical sequence is:

1. Build a `MemoryQuery` from the supplied query and filter arguments.
2. Ask the store for candidate memories matching supported structured filters.
3. Run each configured ranker against the candidate set.
4. If a `LifecycleEngine` is configured, calculate lifecycle scores and include its ordering as an additional ranking signal.
5. Combine ranking lists with `RankFusion` when ranking signals are available.
6. Apply `offset` and `limit` to the final ordered results.

```mermaid
flowchart TD
    Q[Query and filters] --> S[MemoryStore.search]
    S --> C[Candidate memories]
    C --> R1[Ranker 1]
    C --> R2[Ranker 2]
    C --> L[Optional lifecycle scoring]
    R1 --> F[RankFusion]
    R2 --> F
    L --> F
    F --> P[Apply offset and limit]
    P --> OUT[Retrieved memories]
```

Important implementation boundary: `InMemoryStore.search()` applies structured filters such as memory type, source, metadata equality, and creation-time bounds. It does not perform full-text or semantic matching on `MemoryQuery.query`, and it does not apply pagination. Query-text ranking is the responsibility of rankers; final pagination is performed by `RetrievalEngine` after ranking and fusion.

If no ranker and no lifecycle engine are configured, retrieval returns the filtered candidate order supplied by the store, with pagination applied by the engine.

### 5.3 Rank fusion

`RankFusion` uses weighted reciprocal rank fusion. For a memory appearing at rank position `r` in a ranking list, its contribution from that list is:

\[
\frac{w}{k + r}
\]

where `w` is that ranking's weight and `k` is the fusion constant. Contributions are summed across ranking lists. Rank positions are one-based. The algorithm combines relative ordering rather than assuming that scores from different rankers share the same scale.

When configuring `RetrievalEngine`, `ranking_weights` must contain one weight for every configured ranker, plus one additional weight when lifecycle ranking is enabled. Weights must be finite, non-negative numeric values; booleans are not accepted as numeric weights.

### 5.4 Lifecycle scoring

`LifecycleEngine` chooses the strategy configured by `MemoryConfig`:

- `EXPONENTIAL`: exponential lifecycle scoring.
- `HYBRID`: hybrid lifecycle scoring.
- `ADAPTIVE`: adaptive scoring, which requires an `AdaptiveStrategy` to be injected into the engine.

If decay is disabled, the lifecycle score is `1.0`. Semantic and procedural memories without an explicit per-memory decay rate also receive `1.0`. Otherwise, the memory's own `decay_rate` takes precedence over `MemoryConfig.default_decay_rate`.

Adaptive scoring is agent-scoped and requires a non-empty `agent_id`. The strategy uses the agent's adaptive model when sufficient feedback samples exist and falls back to its baseline model during cold start. See [Adaptive Learning](ADAPTIVE_LEARNING.md) for the learning workflow and state model, and [Memory Lifecycle](MEMORY_LIFECYCLE.md) for lifecycle policy details.

### 5.5 Adaptive learning and state persistence

The learning path is separate from ordinary retrieval:

```mermaid
sequenceDiagram
    participant App as Application
    participant Coord as AdaptiveLearningCoordinator
    participant Features as FeatureExtractor
    participant Learner as Online Learner
    participant State as AdaptiveStateStore
    App->>Coord: learn(memory, feedback, agent_id, now, decay_rate)
    Coord->>Coord: Validate feedback references memory
    Coord->>State: Load model for agent
    State-->>Coord: Existing model or no model
    Coord->>Features: Extract lifecycle features
    Features-->>Coord: Feature vector
    Coord->>Learner: Update model using feedback
    Learner-->>Coord: Updated AdaptiveModel
    Coord->>State: Save updated model
    Coord-->>App: Learning operation complete
```

The adaptive state store is keyed by agent identity and stores model state, not the agent's memory records. `InMemoryAdaptiveStateStore`, `JSONAdaptiveStateStore`, and `SQLiteAdaptiveStateStore` implement the adaptive-state contract. Choosing JSON or SQLite for adaptive state does not make `InMemoryStore` persistent.

### 5.6 Consolidation

Consolidation is deliberately split into orchestration and application:

1. `CandidateSelector` selects memories for consideration.
2. A `MemoryGrouper` groups related candidates using a supplied similarity provider or another grouping implementation.
3. `ConsolidationEngine` invokes the supplied `ConsolidationProvider` for each group and validates the returned `ConsolidationResult` objects and source identifiers.
4. `ConsolidationApplier` applies a result by creating a semantic memory in the memory store.

```mermaid
flowchart TD
    STORE[MemoryStore] --> SELECT[CandidateSelector]
    SELECT --> GROUP[MemoryGrouper]
    GROUP --> PROVIDER[ConsolidationProvider]
    PROVIDER --> RESULT[ConsolidationResult]
    RESULT --> ENGINE[ConsolidationEngine validation]
    ENGINE --> APPLY[ConsolidationApplier]
    APPLY --> NEW[New semantic memory]
    NEW --> STORE
```

The provider is an interface: an application may implement it using an LLM, but the library does not ship a specific LLM-backed provider. The engine does not itself persist results. Applying a result is a separate operation. The applier records source-memory provenance in metadata and does not delete the original memories.

### 5.7 Evaluation

`RetrievalEvaluator` runs an `EvaluationDataset` against a supplied retrieval engine for configured k values. It aggregates precision, recall, NDCG, and mean reciprocal rank. Evaluation is an assessment layer; it does not automatically tune rankers or change retrieval configuration.

## 6. State and persistence boundaries

The distinction between memory records and adaptive state is fundamental:

| State | Abstraction | Included implementation | Persistence behaviour |
|---|---|---|---|
| Memory records | `MemoryStore` | `InMemoryStore` | Process-local; not persisted across restarts |
| Adaptive model state | `AdaptiveStateStore` | In-memory, JSON, SQLite | Depends on selected adaptive-state backend |
| Evaluation data | `EvaluationDataset` | In-memory model | Supplied by the application |
| Consolidation output | `ConsolidationResult` | Result model | Persisted only when passed to `ConsolidationApplier` |

Do not describe JSON or SQLite adaptive-state backends as JSON or SQLite memory databases. A persistent memory-record backend would need to implement `MemoryStore` separately.

## 7. Extension points

The architecture is designed to allow applications to provide implementations at well-defined boundaries.

| Interface or abstraction | Extension purpose | Application responsibility |
|---|---|---|
| `MemoryStore` | Replace or extend memory-record storage | Implement the complete storage contract and its filtering semantics |
| `MemoryRanker` | Add a ranking signal | Return an ordered list of candidate `Memory` objects |
| `EmbeddingProvider` | Supply embeddings for semantic ranking | Implement embedding generation and consistent vector dimensions |
| `LifecycleStrategy` | Add a lifecycle scoring policy | Implement scoring semantics and boundary behaviour |
| `AdaptiveStateStore` | Change adaptive-state persistence | Implement load, save, and reset semantics |
| `SimilarityProvider` | Supply pairwise similarity for grouping | Return a valid similarity value for a pair of memories |
| `MemoryGrouper` | Change consolidation grouping | Group candidates while preserving the grouping contract |
| `ConsolidationProvider` | Generate consolidated content | Return validated source-linked `ConsolidationResult` objects |
| Observer interface | Consume observability events | Handle events without destabilising core operations |

A custom implementation should be tested against the interface contract, not only against the particular built-in implementation.

## 8. Error handling and operational behaviour

The library validates inputs at subsystem boundaries. Invalid model values, incompatible component types, malformed ranking weights, missing adaptive agent identifiers, and inconsistent consolidation results are rejected rather than silently coerced.

`EventEmitter` isolates observer exceptions: an observer failure is logged and does not propagate through the normal event-emission path. This is intended to prevent telemetry consumers from breaking memory operations. It also means applications should monitor their observer logs if event delivery is operationally important.

The current `InMemoryStore` is not a distributed store and does not provide cross-process coordination or persistence guarantees. The adaptive JSON state implementation uses atomic replacement for writes, but it is not a multi-writer coordination system. The SQLite adaptive-state implementation is separate from memory-record storage.

## 9. Design constraints and trade-offs

### 9.1 Storage abstraction versus backend capabilities

A common `MemoryStore` contract makes higher-level components replaceable, but different backends may have different performance and query capabilities. A custom backend must implement the defined semantics consistently. Do not assume that every backend performs vector search, full-text search, or server-side pagination.

### 9.2 Ranking modularity versus score calibration

Independent rankers can use different scoring methods and scales. Reciprocal rank fusion reduces the need to calibrate raw scores, but the relative influence of each ranker still depends on its configured weight and ordering quality.

### 9.3 Adaptive lifecycle versus cold start

Adaptive scoring can learn from feedback, but it needs meaningful feedback and enough samples. Baseline scoring is used before the configured minimum sample threshold is reached. Feedback should represent an actual usefulness signal; merely exposing a memory to an agent should not automatically be treated as positive feedback.

### 9.4 Consolidation versus source preservation

Consolidation creates a new semantic representation and records provenance. It does not delete source memories. Deletion or archival policy remains an explicit application-level decision.

### 9.5 Framework independence versus integration work

Avoiding mandatory framework and provider dependencies keeps the core portable. The trade-off is that applications must supply integrations such as embedding generation, LLM-backed consolidation, agent orchestration, and production storage when needed.

## 10. Testing architecture changes

Choose tests that match the layer being changed:

- **Models:** construction, type checks, validation, timestamp rules, and update semantics.
- **Storage:** CRUD behaviour, missing and duplicate identifiers, filtering, defensive-copy behaviour, and custom-backend contract compliance.
- **Retrieval:** candidate filtering, ranker invocation, rank fusion, lifecycle integration, pagination, and empty candidate sets.
- **Lifecycle:** strategy selection, decay-disabled behaviour, persistent memory types, per-memory overrides, timezone validation, and adaptive cold start.
- **Adaptive learning:** feedback-to-memory validation, feature extraction, learner updates, agent isolation, and state-store round trips.
- **Consolidation:** candidate coverage, grouping, provider result validation, provenance, idempotency, and source-memory preservation.
- **Evaluation:** metric edge cases and aggregation across evaluation cases.
- **Observability:** event shape, observer registration, observer failures, and emitted lifecycle/retrieval events.

Prefer deterministic unit tests. External services should be isolated behind interfaces and tested separately from the core suite.

## 11. Compatibility and public API changes

Memory on Steroids is distributed as a Python package, so public API changes can affect downstream applications. Before changing a public class, function, enum, constructor, or method:

1. Search the package, tests, README, and documentation for its usage.
2. Determine whether the symbol is part of the documented public API.
3. Check whether the change alters a signature, default, validation rule, or behavioural guarantee.
4. Add tests for the intended behaviour and relevant edge cases.
5. Update examples and all affected documentation.
6. Record breaking changes and migration guidance in release notes.

Avoid renaming or removing public interfaces as part of an unrelated refactor. Where possible, introduce a deprecation path before a breaking change.

## 12. Related documentation

- [Cognitive Architecture](COGNITIVE_ARCHITECTURE.md): relationship to the CoALA framework and the library's memory categories.
- [Memory Lifecycle](MEMORY_LIFECYCLE.md): lifecycle scoring, decay strategies, and memory-type policy.
- [Adaptive Learning](ADAPTIVE_LEARNING.md): feedback, feature extraction, adaptive models, and state persistence.
- [Design Decisions](DESIGN_DECISIONS.md): rationale behind important architectural choices.
- [Roadmap](ROADMAP.md): planned work. Roadmap items should not be treated as released functionality.

## 13. Source of truth

This document is an architectural guide, not a substitute for implementation contracts. For exact signatures, defaults, validation rules, and edge-case behaviour, consult the source code and tests. If this document and the implementation disagree, treat the discrepancy as a documentation or implementation issue that must be resolved explicitly; do not silently assume that a planned capability already exists.
