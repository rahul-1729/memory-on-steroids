# Introduction to Memory on Steroids

Memory on Steroids is a modular, framework-agnostic memory-management library for AI agents. It provides components for representing, storing, retrieving, ranking, and managing memories over time.

The library is designed around a simple separation of responsibilities:

- The **agent application** decides what information is worth remembering, when to retrieve it, how to use retrieved context, and when feedback is meaningful.
- The **memory-management layer** provides memory records, storage and retrieval interfaces, ranking strategies, lifecycle scoring, adaptive model learning, and consolidation primitives.
- The **model and infrastructure providers** supply capabilities such as language-model generation, embeddings, persistent databases, and external services.

Memory on Steroids does not attempt to be a complete agent framework. It is a composable layer that can be integrated into different agent architectures.

## 1. Why agents need memory management

A language model can reason over the context provided to it, but an application cannot assume that every useful fact, decision, or interaction will remain available in every future request.

An agent that operates across multiple interactions needs a way to:

- Preserve useful information beyond the current model context.
- Retrieve information relevant to the current task.
- Distinguish events from general facts and repeatable procedures.
- Track how memories are accessed and updated.
- Apply retention or decay policies where appropriate.
- Combine information from multiple memories.
- Learn from meaningful feedback about memory usefulness.

Without a deliberate memory-management layer, applications often accumulate ad hoc prompt history, application-specific dictionaries, or loosely structured vector-store records. Those approaches can be useful, but they do not by themselves define a consistent lifecycle for memory.

Memory on Steroids provides reusable abstractions for these responsibilities. It does not decide the application's memory policy on its behalf.

## 2. A memory record

The central data structure is `Memory`. A memory stores content together with information that can be used by storage, retrieval, lifecycle, and application logic.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType

memory = Memory(
    content="The project uses PostgreSQL for its primary database.",
    memory_type=MemoryType.SEMANTIC,
    importance=0.9,
    source="project-notes",
    metadata={"project": "agent-platform"},
)
```

A `Memory` record includes:

| Field | Purpose |
|---|---|
| `content` | The memory's text content |
| `memory_type` | One of the supported `MemoryType` values |
| `importance` | Application-provided importance from `0.0` to `1.0` |
| `access_count` | Number of recorded accesses |
| `last_accessed_at` | Timestamp of the most recently recorded access, if any |
| `decay_rate` | Optional per-memory lifecycle decay-rate override |
| `id` | String identifier generated as a UUID by default |
| `created_at` | Time the record was created |
| `updated_at` | Time the record was last updated through its update method |
| `metadata` | Application-defined structured attributes |
| `source` | Optional origin label |

Timestamps must be timezone-aware. Content must not be empty. Importance must be between `0.0` and `1.0`. The model validates the supported types and numeric constraints when a record is created.

The `Memory` object is a data model, not an embedding or a database row with built-in persistence. A storage implementation is responsible for retaining and returning records.

## 3. Four memory types

Memory on Steroids defines four memory categories:

- `WORKING`
- `EPISODIC`
- `SEMANTIC`
- `PROCEDURAL`

The categories are inspired by the cognitive architecture for language agents (CoALA). They provide a useful conceptual organization for agent memory, but the package does not automatically classify content into these types.

### Working memory

Working memory represents information relevant to the agent's current task or active context.

Examples:

- Constraints for the task currently being executed.
- Intermediate findings needed during a multi-step workflow.
- A temporary plan or unresolved subtask.

Working memory is often short-lived in an application design. The package defines the memory type, but it does not automatically expire or clear working memories at the end of a task.

### Episodic memory

Episodic memory represents experiences or events.

Examples:

- A previous conversation or interaction.
- A task the agent completed.
- A decision made during a planning session.
- An outcome observed after a tool call.

Episodic memories can help an agent recall what happened, when it happened, and what the outcome was.

### Semantic memory

Semantic memory represents facts, concepts, and general knowledge.

Examples:

- A confirmed project technology choice.
- A user's stable formatting preference.
- A known relationship between two concepts.
- A fact extracted and validated from prior interactions.

Semantic information may remain useful over a long period. In the current lifecycle implementation, semantic memories are treated as persistent by default when their individual `decay_rate` is not set.

### Procedural memory

Procedural memory represents instructions, methods, and repeatable ways of doing something.

Examples:

- Steps for validating a generated report.
- A documented workflow for deploying an application.
- A procedure for handling a known class of support request.

Procedural memories can guide future agent behaviour. In the current lifecycle implementation, procedural memories are treated as persistent by default when their individual `decay_rate` is not set.

The four categories are not a requirement that every agent must use all four. Choose the categories that fit the tasks and memory policy of your application.

See [Memory types](memory-types.md) for a deeper discussion.

## 4. The memory-management lifecycle

A memory system is more than a place to store text. Memories may be created, retrieved, accessed, updated, ranked, consolidated, or eventually treated as less relevant under a lifecycle policy.

```mermaid
flowchart TD
    A[Agent or application observes information] --> B[Application memory policy]
    B --> C[Create Memory]
    C --> D[MemoryStore]
    D --> E[Candidate selection]
    E --> F[Retrieval and ranking]
    F --> G[Agent uses retrieved context]
    G --> H[Record access or update]
    H --> D
    D --> I[Lifecycle scoring]
    I --> J[Retention and prioritization]
    D --> K[Consolidation candidate selection]
    K --> L[Grouping and consolidation provider]
    L --> M[ConsolidationResult]
    M --> N[ConsolidationApplier]
    N --> D
```

This is a conceptual workflow, not an automatic pipeline executed in full by one class. The application orchestrates the components and determines when each operation should run.

### Creation and storage

The application creates a `Memory` record and adds it to a `MemoryStore`.

The current built-in ordinary memory store is `InMemoryStore`. It supports basic record operations but does not persist records across process restarts.

### Retrieval and ranking

`RetrievalEngine` asks the store for candidate memories using structured filters, then applies configured rankers. Rankers can include lexical or semantic approaches. Multiple ranking lists can be combined using reciprocal rank fusion.

The retrieval engine applies offset and limit after ranking and fusion.

### Access and updates

A memory can record access using `record_access()`. The method increments `access_count` and updates `last_accessed_at`.

When using `InMemoryStore`, returned records are defensive copies. After changing a retrieved record, write it back using `store.update(memory)`.

### Lifecycle scoring

`LifecycleEngine` calculates a lifecycle score using the configured decay strategy. The library includes exponential, hybrid, and adaptive strategy options, with adaptive scoring requiring an injected adaptive strategy.

Lifecycle scoring is distinct from query relevance. A memory can be highly relevant to a query while also being old, or it can have high lifecycle value while not matching the current query.

### Consolidation

Consolidation can group related candidate memories and use a provider to produce a consolidated representation. The application supplies the provider and similarity implementation.

`ConsolidationEngine` orchestrates candidate selection, grouping, and provider calls. `ConsolidationApplier` applies a validated result to the memory store as a semantic memory and records source-memory provenance. Applying a consolidation does not delete the original memories.

## 5. Retrieval and ranking

Retrieval starts with a query and a candidate set. A ranker orders candidate memories according to a particular signal.

The package includes:

- `BM25Ranker` for lexical ranking.
- `SemanticRanker` for cosine-similarity ranking using an injected `EmbeddingProvider`.
- `RankFusion` for combining multiple ranking lists with weighted Reciprocal Rank Fusion.

The package defines the embedding-provider interface but does not ship a concrete embedding model or provider.

A basic lexical retrieval setup:

```python
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore

store = InMemoryStore()

retrieval = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)

results = retrieval.retrieve(
    query="database technology",
    limit=5,
)
```

The store is responsible for structured candidate filtering. The ranker is responsible for ordering the candidates it receives. The retrieval engine coordinates those steps and applies pagination after ranking.

A vector database is not required to use the core memory model or a lexical ranker. Conversely, Memory on Steroids is not itself a vector database. An application can supply an embedding provider or integrate an external vector index where its architecture requires one.

See [Retrieval](../core/retrieval.md) and [Ranking](../core/ranking.md).

## 6. Adaptive learning

Adaptive learning provides a way to update lifecycle model state from feedback about memory usefulness.

The main components are:

- `AdaptiveFeedback`, which represents a feedback observation.
- `AdaptiveLearningCoordinator`, which coordinates feature extraction, model updates, and state persistence.
- `AdaptiveLearner`, which performs the learning update.
- `AdaptiveStateStore`, which stores adaptive model state.
- `AdaptiveStrategy`, which can use learned state when calculating lifecycle scores.

Feedback may come from explicit user input, human evaluation, agent outcomes, or task outcomes, according to the supported `FeedbackSource` values.

The application must decide when feedback is meaningful and provide it. Merely retrieving a memory does not prove that it was useful.

Adaptive model state is stored separately from ordinary memory records. The built-in adaptive state backends do not turn `InMemoryStore` into a persistent memory-record database.

See [Adaptive learning](../core/adaptive-learning.md) and [Adaptive learning architecture](../ADAPTIVE_LEARNING.md).

## 7. Consolidation and provenance

As an application accumulates memories, it may have multiple records describing related information. Consolidation can produce a more compact representation from a group of source memories.

The consolidation subsystem separates several responsibilities:

1. `CandidateSelector` chooses candidate memories.
2. `MemoryGrouper` groups related candidates.
3. `ConsolidationProvider` generates a consolidated representation for a group.
4. `ConsolidationEngine` coordinates the workflow and validates the provider results.
5. `ConsolidationApplier` writes the result to the memory store.

The library provides grouping and orchestration components, but it does not bundle an LLM-backed consolidation provider. The application supplies the provider and any required similarity implementation.

A `ConsolidationResult` records source memory IDs and confidence. The applier stores provenance in the resulting semantic memory's metadata. Original source memories are not deleted by the applier.

Provenance matters because derived memories may need to be reviewed or corrected if their source information changes.

## 8. How the library differs from adjacent tools

Memory on Steroids is designed to complement, not replace, other infrastructure.

| Tool or layer | Primary responsibility | Relationship to Memory on Steroids |
|---|---|---|
| Agent framework | Agent execution, prompts, tools, orchestration | The application integrates the memory layer into its execution flow |
| Language model | Text generation and reasoning | The application supplies the model; the package does not include one |
| Embedding provider | Convert content into vectors | Implement or integrate `EmbeddingProvider` for semantic ranking |
| Vector database | Store and search vector representations | Can be used by an application or custom integration; not bundled as the core store |
| Application database | Persist application and memory records | Can back a custom `MemoryStore` |
| Memory on Steroids | Memory records, storage contracts, retrieval, ranking, lifecycle, adaptive learning, consolidation | Provides reusable memory-management components |

A vector database can help retrieve semantically similar records, but similarity search alone does not define memory types, access tracking, lifecycle policy, feedback-driven lifecycle learning, or consolidation provenance.

An agent framework may provide a conversation-history or memory abstraction, but that does not necessarily provide the same lifecycle and ranking components. The exact comparison depends on the framework and its version.

## 9. Architectural principles

The library follows several design principles.

### Framework independence

The core interfaces do not require a specific agent framework. Applications can integrate the package into a custom agent loop or call it from framework orchestration code.

### Explicit extension points

Storage, embedding, ranking, consolidation, adaptive state, and observability have defined interfaces. Applications can provide their own implementations where the built-in components are not sufficient.

### Separation of concerns

Memory records, adaptive model state, embedding generation, LLM calls, and agent execution are separate responsibilities. This makes it possible to replace one layer without redesigning the entire application.

### Testable components

Core components can be tested independently. Retrieval metrics and evaluation datasets provide a foundation for comparing ranking configurations.

### Provenance-aware consolidation

Consolidated memories retain source-memory identifiers so applications can trace derived content back to its inputs.

## 10. What is included today

The following table summarizes the implemented scope described by the current package source.

| Capability | Current implementation |
|---|---|
| Memory record model | `Memory` with type, importance, access, timestamps, metadata, source, and optional decay rate |
| Memory categories | Working, episodic, semantic, procedural |
| Ordinary memory storage | `InMemoryStore` |
| Storage extension point | `MemoryStore` abstract interface |
| Lexical retrieval | `BM25Ranker` |
| Semantic retrieval | `SemanticRanker` with an injected provider |
| Embedding extension point | `EmbeddingProvider` |
| Multiple rankers | Supported by `RetrievalEngine` |
| Rank fusion | Weighted Reciprocal Rank Fusion |
| Lifecycle scoring | Exponential, hybrid, and adaptive strategies |
| Adaptive learning | Feedback, feature extraction, learner, coordinator, and state stores |
| Adaptive state persistence | In-memory, JSON, and SQLite backends |
| Consolidation | Candidate selection, grouping, provider orchestration, and application |
| Retrieval evaluation | Precision@K, Recall@K, NDCG@K, and MRR |
| Observability | Event and observer interfaces |

## 11. What the library does not provide

The boundaries are as important as the included features.

The current package does not provide:

- An LLM or model inference client.
- An agent executor or tool-calling framework.
- Automatic extraction of memories from conversations.
- Automatic classification of content into memory types.
- A built-in concrete embedding provider.
- A bundled vector database.
- A built-in persistent ordinary memory-record store.
- An LLM-backed consolidation provider.
- A complete tenant authorization, consent, encryption, or deletion system.
- Automatic evaluation-label generation.
- A complete end-to-end agent evaluation framework.

These capabilities can be supplied by the application or by integrations built around the package.

## 12. A minimal end-to-end starting point

The following example stores a memory and retrieves it with BM25. It is a small starting point, not a complete agent implementation.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType

store = InMemoryStore()

store.add(
    Memory(
        content="The project uses PostgreSQL for its primary database.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        source="project-notes",
    )
)

retrieval = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)

memories = retrieval.retrieve(
    query="Which database does the project use?",
    limit=5,
)

for memory in memories:
    print(memory.content)
```

This example demonstrates storage and lexical retrieval. A production agent still needs application-level policies for memory extraction, authorization, persistence, prompt construction, feedback, and retention.

## 13. Suggested reading path

If you are new to the project, read the documentation in this order:

1. [Memory types](memory-types.md) explains the four categories and how to choose between them.
2. [CoALA architecture](coala-architecture.md) explains the conceptual inspiration and how it relates to the implementation.
3. [Memory lifecycle](memory-lifecycle.md) explains lifecycle scoring, decay, and retention behaviour.
4. [Installation](../getting-started/installation.md) covers package installation.
5. [Quickstart](../getting-started/quickstart.md) walks through basic storage and retrieval.
6. [Architecture](../ARCHITECTURE.md) describes the component boundaries and data flow.
7. [Agent integration](../guides/agent-integration.md) shows how to connect the library to an agent application.

## 14. Project links

- GitHub: https://github.com/vichleet/memory-on-steroids
- PyPI: https://pypi.org/project/memory-on-steroids/

For implementation details, use the API documentation and source references linked throughout this guide.
