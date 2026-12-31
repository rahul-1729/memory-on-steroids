# Memory on Steroids

<p align="center">
  <img src="assets/banner.png" alt="Memory on Steroids project banner" width="700">
</p>

<p align="center">
  <a href="https://pypi.org/project/memory-on-steroids/">
    <img src="https://img.shields.io/pypi/v/memory-on-steroids" alt="PyPI version">
  </a>
  <a href="https://pypi.org/project/memory-on-steroids/">
    <img src="https://img.shields.io/pypi/pyversions/memory-on-steroids" alt="Supported Python versions">
  </a>
  <a href="https://github.com/vichleet/memory-on-steroids/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License">
  </a>
</p>

<p align="center">
  <strong>A modular, framework-agnostic memory management library for AI agents.</strong>
</p>

<p align="center">
  Organize memories. Retrieve what matters. Learn from feedback. Adapt over time.
</p>

---

## Table of Contents

- [What is Memory on Steroids?](#what-is-memory-on-steroids)
- [Why another memory library?](#why-another-memory-library)
- [Core concepts](#core-concepts)
  - [Four memory types](#four-memory-types)
  - [Memory lifecycle](#memory-lifecycle)
- [Capabilities](#capabilities)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Working with memories](#working-with-memories)
  - [Create and store memories](#create-and-store-memories)
  - [Read, update, and delete](#read-update-and-delete)
  - [Search with structured filters](#search-with-structured-filters)
- [Retrieval and ranking](#retrieval-and-ranking)
  - [Lifecycle-aware retrieval](#lifecycle-aware-retrieval)
  - [Multiple rankers and weighted rank fusion](#multiple-rankers-and-weighted-rank-fusion)
  - [Semantic and keyword ranking](#semantic-and-keyword-ranking)
- [Memory lifecycle and decay](#memory-lifecycle-and-decay)
- [Adaptive learning](#adaptive-learning)
  - [Learning from feedback](#learning-from-feedback)
  - [Persisting adaptive state](#persisting-adaptive-state)
- [Memory consolidation](#memory-consolidation)
- [Evaluation and observability](#evaluation-and-observability)
- [Integrating with an AI agent](#integrating-with-an-ai-agent)
- [Architecture](#architecture)
- [Storage and persistence boundaries](#storage-and-persistence-boundaries)
- [Design principles](#design-principles)
- [Current limitations](#current-limitations)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [References](#references)
- [License](#license)

---

## What is Memory on Steroids?

Memory on Steroids is a modular Python library for managing memory in AI agents. It provides abstractions and components for representing memories, storing them, retrieving relevant information, managing memory lifecycle, learning from feedback, and consolidating related experiences.

The project is inspired by [CoALA (Cognitive Architectures for Language Agents)](https://arxiv.org/abs/2309.02427). CoALA provides a useful conceptual foundation for thinking about an agent's memory as more than a single collection of text or embeddings. It distinguishes different kinds of memory according to the role they play in an agent's cognition.

Memory on Steroids currently models four memory categories:

- **Working memory** stores information relevant to the agent's current task or active context.
- **Episodic memory** stores experiences, interactions, and events from the past.
- **Semantic memory** stores generalized knowledge, facts, and concepts.
- **Procedural memory** stores reusable skills, workflows, and methods.

The library goes beyond basic memory storage. Its architecture separates retrieval, ranking, lifecycle scoring, adaptive learning, consolidation, evaluation, and observability into distinct components. This separation makes it possible to evolve memory-management policies without coupling the entire system to a particular agent framework, language model, embedding provider, or database.

Memory on Steroids is **framework-agnostic**. It can be used directly from Python or integrated into an application built with LangChain, LlamaIndex, CrewAI, AutoGen, PydanticAI, or a custom agent architecture. These frameworks are not required dependencies, and dedicated framework adapters are not included in the current core release.

The project does not provide an LLM or require a specific model provider. It is intended to be the memory-management layer around the agent you already have.

## Why another memory library?

Many agent applications begin with a straightforward approach: store conversation text, create embeddings, and retrieve the nearest vectors when a new request arrives. That can be useful, but it leaves several memory-management questions to the application:

- Are all memories the same kind of information?
- Should a temporary task detail be retained in the same way as a stable fact?
- How should recency, importance, access history, and relevance influence retrieval?
- How can retrieval priorities improve when an application receives feedback?
- How can repeated experiences be consolidated into more general knowledge?
- How can the storage, ranking, lifecycle, and learning policies evolve independently?

Memory on Steroids is an attempt to provide a modular foundation for exploring these questions.

Its central design idea is that **memory representation, memory persistence, retrieval relevance, lifecycle priority, and learning from feedback are related concerns, but they should not be collapsed into one component**.

The library is an evolving project. The current release provides core models, interfaces, and implementations for several of these responsibilities; it does not claim to be a complete production memory platform with every database and model integration built in.

## Core concepts

### Four memory types

The four memory categories are based on the CoALA framing. They describe the role of a memory, not necessarily the physical storage technology used for it.

| Memory type | What it represents | Example |
| --- | --- | --- |
| `WORKING` | Active task context and temporary information | "The agent is currently debugging the authentication module." |
| `EPISODIC` | A specific past event or interaction | "The previous deployment failed because an environment variable was missing." |
| `SEMANTIC` | Generalized facts and knowledge | "Required environment variables must be configured before deployment." |
| `PROCEDURAL` | Reusable methods and workflows | "Check environment variables before running a production deployment." |

The categories help an application apply different retrieval and retention policies. For example, a working memory may be useful for a short period, while a validated procedure may remain useful across many tasks.

The categories do not, by themselves, guarantee a particular retention policy. Lifecycle behavior is configured separately.

### Memory lifecycle

A memory-management system needs to consider what happens after a memory is created. A useful lifecycle may involve:

1. **Creation:** represent a piece of information as a memory.
2. **Classification:** assign a memory category and relevant metadata.
3. **Storage:** persist the memory using a configured store.
4. **Retrieval:** identify candidate memories for a query.
5. **Prioritization:** rank candidates using relevance and lifecycle signals.
6. **Access and feedback:** record usage and receive feedback about usefulness.
7. **Consolidation:** combine related experiences into more general knowledge where appropriate.
8. **Retention or forgetting:** determine whether a memory should continue to receive retrieval priority or eventually be archived or removed.

These are conceptual lifecycle stages, not a mandatory automatic pipeline. The application decides when to create memories, collect feedback, run consolidation, or delete records.

In particular, **decay is not the same as deletion**. Lifecycle scoring changes the priority of a memory during retrieval. It does not automatically remove the memory from the underlying store.

## Capabilities

The current codebase includes the following components:

| Capability | What it provides |
| --- | --- |
| Four memory categories | Working, episodic, semantic, and procedural memory types. |
| Memory data model | Content, type, importance, timestamps, access count, metadata, source, and optional per-memory decay rate. |
| Storage abstraction | A `MemoryStore` interface and an `InMemoryStore` implementation for memory records. |
| Structured queries | Filtering by memory type, source, metadata, creation-time boundaries, offset, and limit. |
| Retrieval engine | Candidate retrieval with optional rankers and lifecycle-aware ranking. |
| Ranking | BM25 keyword ranking, semantic ranking through a pluggable embedding provider, and weighted Reciprocal Rank Fusion. |
| Lifecycle strategies | Exponential, hybrid, and adaptive lifecycle strategies. |
| Adaptive learning | Online logistic-regression learning from memory feedback, including cold-start handling. |
| Adaptive-state persistence | In-memory, JSON, and SQLite stores for adaptive learning state. |
| Consolidation | Candidate selection, grouping, consolidation-provider abstraction, result validation, and application of consolidated memories. |
| Evaluation | Retrieval evaluation models and common ranking metrics. |
| Observability | Event-emission abstractions and event models for instrumenting memory operations. |

Some capabilities are interfaces intended for application-specific implementations. For example, the semantic ranker requires an embedding provider, and the consolidation engine requires a consolidation provider. The library does not bundle a particular embedding model or LLM-based consolidation provider.

## Installation

Memory on Steroids requires **Python 3.12 or later**.

Install the package from PyPI:

```bash
pip install memory-on-steroids
```

To install a specific release:

```bash
pip install memory-on-steroids==0.1.0
```

The package is also compatible with environments managed by `uv`:

```bash
uv add memory-on-steroids
```

Verify the installation:

```bash
python -c "import memory_on_steroids; print(memory_on_steroids.__version__)"
```

The package declares NumPy as a runtime dependency. Development tools such as pytest and Ruff are development dependencies, not runtime requirements.

- **PyPI:** https://pypi.org/project/memory-on-steroids/
- **Source code:** https://github.com/vichleet/memory-on-steroids

## Quick start

The following example creates a memory store, adds a memory, retrieves it by ID, and searches the store.

```python
from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage.in_memory import InMemoryStore
from memory_on_steroids.types import MemoryType

# Create a memory-record store.
store = InMemoryStore()

# Create a memory.
memory = Memory(
    content="The user prefers dark mode.",
    memory_type=MemoryType.SEMANTIC,
    importance=0.8,
    source="settings",
    metadata={"category": "user_preference"},
)

# Store the memory.
store.add(memory)

# Retrieve it by its unique ID.
retrieved = store.get(memory.id)
print(retrieved.content)

# Search for semantic memories from a particular source.
query = MemoryQuery(
    memory_type=MemoryType.SEMANTIC,
    source="settings",
)

results = store.search(query)

for result in results:
    print(result.content)
```

Expected output:

```text
The user prefers dark mode.
The user prefers dark mode.
```

This example uses `InMemoryStore`. Its records live in process memory and are not automatically persisted across application restarts.

## Working with memories

### Create and store memories

A `Memory` represents an individual piece of information managed by the library.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType

memory = Memory(
    content="The previous deployment failed because a required environment variable was missing.",
    memory_type=MemoryType.EPISODIC,
    importance=0.85,
    source="deployment_history",
    metadata={
        "environment": "production",
        "service": "authentication",
    },
)
```

The memory model includes the following fields:

| Field | Purpose |
| --- | --- |
| `content` | The information represented by the memory. |
| `memory_type` | The memory category. |
| `importance` | An importance value between `0.0` and `1.0`. |
| `access_count` | Number of recorded accesses. |
| `last_accessed_at` | Timestamp of the most recent recorded access, if any. |
| `decay_rate` | Optional per-memory decay-rate override. |
| `id` | Unique memory identifier. |
| `created_at` | Creation timestamp. |
| `updated_at` | Most recent update timestamp. |
| `metadata` | Additional structured information. |
| `source` | Optional origin or source label. |

The model validates important invariants, including the importance range, non-negative access count, finite non-negative decay rate, and timezone-aware timestamps.

### Read, update, and delete

The `MemoryStore` abstraction exposes the core operations for managing records. `InMemoryStore` implements these operations.

```python
retrieved = store.get(memory.id)

store.update(
    memory.id,
    content="The deployment checklist now includes environment-variable validation.",
    metadata={"reviewed": True},
)

store.delete(memory.id)
```

A memory can also record an access:

```python
memory.record_access()
```

`record_access()` increments the access count and updates the last-accessed timestamp on that memory object. When using a store, persist the changed record through the store's update operation according to the backend's contract.

`InMemoryStore` uses deep copies when adding, retrieving, updating, listing, and searching records. Mutating an object returned by the store therefore does not silently mutate the stored record. Explicitly call the store's update operation to persist a change.

### Search with structured filters

`MemoryQuery` represents a structured query against the memory store.

```python
from memory_on_steroids.models import MemoryQuery
from memory_on_steroids.types import MemoryType

query = MemoryQuery(
    memory_type=MemoryType.EPISODIC,
    source="conversation",
    limit=10,
    offset=0,
)

memories = store.search(query)

for memory in memories:
    print(memory.content)
```

Supported query fields include:

| Field | Description |
| --- | --- |
| `query` | Optional query text available to the store implementation. |
| `memory_type` | Restrict results to a memory category. |
| `source` | Restrict results to a source label. |
| `metadata` | Filter by metadata values. |
| `created_after` | Include memories created at or after the specified timestamp. |
| `created_before` | Include memories created at or before the specified timestamp. |
| `offset` | Number of matching records to skip. |
| `limit` | Maximum number of records to return. |

The query model validates pagination values and timezone-aware time boundaries.

## Retrieval and ranking

Storage answers the question, "Which records match these filters?" Retrieval and ranking address a different question: "Which of the candidate memories should the agent see first?"

`RetrievalEngine` coordinates candidate retrieval, optional ranking components, lifecycle scoring, and rank fusion.

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.types import MemoryType

retrieval = RetrievalEngine(store)

results = retrieval.retrieve(
    memory_type=MemoryType.EPISODIC,
    source="deployment_history",
    limit=5,
)

for memory in results:
    print(memory.content)
```

Without configured rankers or a lifecycle engine, the retrieval engine returns filtered candidates in the order supplied by the store. Ranking behavior is introduced by configuring rankers and/or lifecycle scoring.

### Lifecycle-aware retrieval

A lifecycle engine can be attached to the retrieval engine so that lifecycle priority contributes to the final ranking.

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.types import DecayStrategy, MemoryType

config = MemoryConfig(
    decay_strategy=DecayStrategy.HYBRID,
    default_decay_rate=0.1,
)

lifecycle = LifecycleEngine(config)

retrieval = RetrievalEngine(
    store,
    lifecycle_engine=lifecycle,
)

results = retrieval.retrieve(
    memory_type=MemoryType.EPISODIC,
    limit=5,
)
```

The lifecycle engine supplies a ranking signal. It does not delete memories or replace the underlying store.

### Multiple rankers and weighted rank fusion

The retrieval engine can combine multiple rankers. It uses `RankFusion`, which implements Reciprocal Rank Fusion (RRF), to combine ranked lists.

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.retrieval.bm25 import BM25Ranker

retrieval = RetrievalEngine(
    store,
    rankers=[
        BM25Ranker(),
    ],
)

results = retrieval.retrieve(
    query="deployment environment variable failure",
    limit=5,
)
```

When multiple rankers are configured, optional `ranking_weights` can control their relative contribution to the fused ranking. If lifecycle ranking is enabled, it is also included in the configured ranking inputs, so the weight list must contain one value for each configured ranker plus the lifecycle ranking input.

The fusion implementation uses weighted Reciprocal Rank Fusion. RRF combines positions in ranked lists rather than assuming that scores from different rankers are directly comparable.

### Semantic and keyword ranking

The package includes:

- `BM25Ranker` for lexical ranking.
- `SemanticRanker` for embedding-based semantic ranking.
- `RankFusion` for combining ranking results.

The semantic ranker depends on the `EmbeddingProvider` abstraction. An application supplies an implementation that can embed one text or a batch of texts.

```python
from memory_on_steroids.retrieval.embedding import EmbeddingProvider
from memory_on_steroids.retrieval.semantic import SemanticRanker
from memory_on_steroids.retrieval.engine import RetrievalEngine

# Your application must implement EmbeddingProvider.
embedding_provider = YourEmbeddingProvider()

semantic_ranker = SemanticRanker(
    embedding_provider=embedding_provider,
)

retrieval = RetrievalEngine(
    store,
    rankers=[semantic_ranker],
)
```

`YourEmbeddingProvider` is a placeholder for an application-defined implementation. Memory on Steroids does not bundle a specific embedding model or provider.

The `EmbeddingProvider` interface defines:

```python
embed(content: str) -> list[float]
embed_many(contents: list[str]) -> list[list[float]]
```

This keeps model and provider choices outside the core library.

## Memory lifecycle and decay

A memory's usefulness can change over time. Lifecycle scoring provides a way to adjust retrieval priority based on temporal and memory-related signals.

The library currently defines three lifecycle strategies:

- **Exponential:** a time-based exponential decay strategy.
- **Hybrid:** combines creation age, time since last access, importance, and access frequency.
- **Adaptive:** uses a learned model to adjust lifecycle priority based on feedback-derived patterns.

The configured strategy is selected through `MemoryConfig`.

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.types import DecayStrategy

config = MemoryConfig(
    decay_strategy=DecayStrategy.HYBRID,
    default_decay_rate=0.1,
    enable_decay=True,
)
```

`default_decay_rate` provides the default rate. A `Memory` can also specify its own optional `decay_rate`, allowing a per-memory override. The lifecycle implementation resolves the applicable rate.

### Why not apply the same decay policy to every memory?

Different memory categories serve different purposes. A temporary working memory may lose value quickly, while a validated procedure or stable semantic fact may remain useful for a long time.

A sensible application policy may therefore treat categories differently:

| Memory type | Possible lifecycle consideration |
| --- | --- |
| Working | Often temporary and task-dependent. |
| Episodic | Recency, importance, and later reuse may affect priority. |
| Semantic | Often persistent; changes in validity or contradictory evidence may matter more than age alone. |
| Procedural | Often persistent and version-sensitive; revise when the procedure or execution evidence changes. |

These are policy considerations, not a claim that the current library automatically enforces a unique decay formula for each category.

### Decay is not deletion

Lifecycle decay changes a memory's priority in retrieval. It does not remove the record from the store. Deletion, archival, and unlearning are separate application or storage operations.

This distinction is important: a memory that is not currently prominent may still be useful later, and reducing its retrieval priority should not silently destroy the underlying information.

## Adaptive learning

Static importance values and fixed lifecycle parameters may not capture how an agent's memory is used in a particular application. The adaptive component provides a way to learn lifecycle-priority patterns from feedback.

The adaptive learning implementation uses online logistic regression. It extracts features from a memory and its lifecycle context, then updates a model using feedback associated with that memory.

The current feature set represents lifecycle information such as:

- Creation age.
- Time since last access.
- Importance.
- Access frequency.

The adaptive strategy learns general lifecycle usefulness patterns. It does not currently model query-specific semantic relevance; query relevance remains the responsibility of retrieval rankers.

### Learning from feedback

`AdaptiveLearningCoordinator` connects the learner, feature extractor, and adaptive-state store.

```python
from datetime import UTC, datetime

from memory_on_steroids.adaptive.coordinator import (
    AdaptiveLearningCoordinator,
)
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.models import AdaptiveFeedback, Memory
from memory_on_steroids.types import FeedbackSource, MemoryType

memory = Memory(
    content="The user prefers concise technical explanations.",
    memory_type=MemoryType.SEMANTIC,
    importance=0.8,
    source="conversation",
)

coordinator = AdaptiveLearningCoordinator(
    learner=AdaptiveLearner(),
    feature_extractor=AdaptiveFeatureExtractor(),
    state_store=InMemoryAdaptiveStateStore(),
)

feedback = AdaptiveFeedback(
    memory_id=memory.id,
    relevance_score=0.9,
    source=FeedbackSource.EXPLICIT_USER,
)

updated_model = coordinator.learn(
    memory,
    feedback,
    agent_id="agent-1",
    now=datetime.now(UTC),
    decay_rate=0.1,
)
```

The coordinator verifies that the feedback refers to the supplied memory, loads or initializes the model for the given `agent_id`, extracts features, updates the learner, and saves the resulting model state.

The `agent_id` is important because it scopes the adaptive state. Applications can maintain separate learned lifecycle models for different agents.

Feedback should represent an actual usefulness signal. Merely retrieving or displaying a memory should not automatically be treated as positive feedback. Applications should define feedback collection carefully so that the model learns from meaningful outcomes.

### Cold-start behavior

A new adaptive model may not have enough feedback to learn reliable weights. The adaptive learning component includes cold-start handling so that learning can begin from a baseline and transition to learned behavior when sufficient training examples have accumulated.

The adaptive learner uses online updates rather than requiring a separate batch-training pipeline. The implementation includes safeguards such as validation, regularization, and bounded numerical updates.

### Persisting adaptive state

Adaptive model state can be stored separately from memory records.

Available adaptive-state implementations include:

- `InMemoryAdaptiveStateStore`
- `JsonAdaptiveStateStore`
- `SQLiteAdaptiveStateStore`

For JSON persistence:

```python
from memory_on_steroids.adaptive.state.json import JsonAdaptiveStateStore

state_store = JsonAdaptiveStateStore("adaptive_state.json")
```

For SQLite persistence:

```python
from memory_on_steroids.adaptive.state.sqlite import SQLiteAdaptiveStateStore

state_store = SQLiteAdaptiveStateStore("adaptive_state.db")
```

These backends persist adaptive learning state. They do **not** persist the memory records held by `InMemoryStore`.

The JSON backend uses atomic replacement when writing state. It is not a multi-writer coordination system. The SQLite adaptive-state implementation opens connections per operation and does not support the special `:memory:` database path because separate connections would not share the same in-memory database.

## Memory consolidation

As an agent accumulates episodic memories, multiple records may describe related events or repeat similar information. Consolidation provides a structured workflow for identifying related memories and producing a more general representation.

The consolidation module separates the process into distinct responsibilities:

1. **Candidate selection** chooses memories eligible for consolidation.
2. **Grouping** identifies related candidate memories.
3. **Consolidation provider** produces a consolidated result for each group.
4. **Validation** checks that the provider's result accounts for the expected source memories.
5. **Application** creates a new memory from the validated result.

The core engine does not prescribe a particular LLM. A `ConsolidationProvider` is an abstraction that the application implements.

A `SimilarityProvider` abstraction supports similarity comparisons. `ThresholdMemoryGrouper` uses a similarity threshold to form groups. The grouping implementation uses connected components, so memories can belong to the same group through a chain of pairwise relationships.

A `ConsolidationResult` contains the consolidated content, source memory IDs, and a confidence value. The engine validates the provider output and source-memory accounting.

The engine and applier are deliberately separate. The consolidation engine produces validated results; `ConsolidationApplier` applies a result to the store by creating a semantic memory with source `"consolidation"` and provenance metadata identifying the source memory IDs and confidence.

The applier is idempotent with respect to an already-applied source-memory set. It does not automatically delete the original memories.

The separation allows an application to choose its own similarity method, grouping policy, and LLM or rule-based consolidation provider.

## Evaluation and observability

### Evaluation

The evaluation module provides data models and retrieval metrics for assessing ranking behavior.

The available metrics include:

- Precision at \(k\).
- Recall at \(k\).
- Normalized Discounted Cumulative Gain at \(k\) (NDCG@k).
- Reciprocal rank.

`RetrievalEvaluator` works with evaluation cases and datasets. These components can be used to compare retrieval configurations and measure whether relevant memories appear near the top of the returned ranking.

Evaluation quality depends on the quality of the evaluation dataset and relevance judgments. The metrics do not automatically establish that a memory system is useful in production.

### Observability

The observability module provides event models, an event-emitter abstraction, and an emitter implementation for instrumenting memory-related operations.

Observability is designed as a cross-cutting concern. It should help an application inspect what the memory layer is doing without forcing the storage, retrieval, lifecycle, or adaptive-learning components to depend on a particular monitoring vendor.

The core abstractions can be connected to application-specific logging, tracing, or metrics infrastructure. A vendor-specific observability integration is not required by the package.

## Integrating with an AI agent

Memory on Steroids is a memory-management library, not a complete agent framework. It does not provide:

- An LLM.
- An agent executor or reasoning loop.
- Tool calling.
- Conversation orchestration.
- A built-in embedding model.
- A built-in LLM-based consolidation provider.

Your application remains responsible for these components.

A typical integration can follow this workflow:

```text
                 USER INPUT
                     |
                     v
              +-------------+
              |  AI AGENT   |
              |  / LLM      |
              +-------------+
                     |
                     v
          +----------------------+
          |  MEMORY ON STEROIDS  |
          +----------------------+
             |       |        |
             v       v        v
          Storage Retrieval Lifecycle
                     |
                     v
              Ranked memories
                     |
                     v
              Agent context
                     |
                     v
               Agent action
                     |
                     v
               Observation
                     |
                     v
             Feedback signal
                     |
                     v
             Adaptive learning
```

A practical application can follow these steps:

1. **Initialize the memory layer.** Configure the memory store, retrieval engine, and any lifecycle or ranking components.
2. **Retrieve context.** Convert the incoming task into a retrieval query and request relevant memories.
3. **Build the agent context.** Select and format the retrieved memories for the LLM or agent.
4. **Execute the task.** Let the agent reason, call tools, and perform its work.
5. **Store useful observations.** Convert relevant outcomes or interactions into appropriately categorized memories.
6. **Collect feedback.** Capture explicit user feedback or a carefully defined application-level usefulness signal.
7. **Update adaptive state.** Pass valid feedback to the adaptive learning coordinator.
8. **Consolidate when appropriate.** Periodically identify related memories and turn repeated experiences into more general knowledge.

The library provides components for several of these steps, but the application controls the overall agent loop and decides when each operation should run.

## Architecture

The project uses a modular architecture. Each package has a focused responsibility and communicates through explicit models and interfaces.

```text
memory_on_steroids/
|
|-- models/
|   |-- memory.py
|   |-- query.py
|   |-- adaptive.py
|   `-- consolidation.py
|
|-- types/
|   |-- memory_type.py
|   |-- decay_strategy.py
|   `-- feedback_source.py
|
|-- storage/
|   |-- base.py
|   `-- in_memory.py
|
|-- retrieval/
|   |-- base.py
|   |-- engine.py
|   |-- embedding.py
|   |-- semantic.py
|   |-- bm25.py
|   `-- fusion.py
|
|-- lifecycle/
|   |-- base.py
|   |-- engine.py
|   `-- strategies/
|
|-- adaptive/
|   |-- coordinator.py
|   |-- features.py
|   |-- learner.py
|   |-- strategy.py
|   `-- state/
|
|-- consolidation/
|   |-- engine.py
|   |-- candidate_selector.py
|   |-- grouping.py
|   |-- threshold_grouper.py
|   |-- similarity.py
|   `-- applier.py
|
|-- evaluation/
|
|-- observability/
|
`-- config.py
```

### Component responsibilities

| Component | Responsibility |
| --- | --- |
| `models` | Defines memory, query, feedback, adaptive-model, and consolidation data structures. |
| `types` | Defines memory categories, lifecycle strategy types, and feedback sources. |
| `storage` | Defines the memory-record storage interface and the in-memory implementation. |
| `retrieval` | Retrieves candidate memories, runs rankers, and combines rankings. |
| `lifecycle` | Computes lifecycle-based priority using configured strategies. |
| `adaptive` | Learns lifecycle-priority patterns from feedback and manages adaptive state. |
| `consolidation` | Selects, groups, validates, and applies consolidated memories. |
| `evaluation` | Provides retrieval evaluation models and ranking metrics. |
| `observability` | Defines event-emission abstractions and event models. |
| `config.py` | Defines the central memory configuration. |

### Separation of responsibilities

The architecture intentionally avoids making every concern part of a single memory class or retrieval function.

- The **store** manages memory records.
- The **retrieval engine** obtains candidates and coordinates ranking.
- **Rankers** produce ordered candidate lists using their own relevance signals.
- The **lifecycle engine** supplies a lifecycle-priority ranking signal.
- **Rank fusion** combines ranking lists.
- The **adaptive coordinator** updates learned lifecycle state from feedback.
- The **consolidation engine** produces validated consolidation results.
- The **consolidation applier** writes consolidated memories to a store.
- **Observability** provides a way to emit events across these operations.

This separation is intended to make individual policies replaceable and testable.

## Storage and persistence boundaries

It is important to distinguish memory-record storage from adaptive-state storage.

### Memory records

The current release includes:

- `MemoryStore`: abstract interface for memory-record operations.
- `InMemoryStore`: in-process implementation.

`InMemoryStore` is useful for development, tests, and applications where process-local memory is sufficient. It does not persist records across restarts and is not a distributed or multi-process storage system.

You can implement `MemoryStore` to connect a database or another storage technology. Potential implementations include PostgreSQL, SQLite, Redis, MongoDB, or a vector database. These are integration possibilities, not built-in memory-record backends in the current release.

### Adaptive learning state

Adaptive model state has separate implementations for in-memory, JSON, and SQLite persistence.

These implementations do not change the persistence behavior of `InMemoryStore`. An application that needs durable memory records must provide a persistent `MemoryStore` implementation independently.

## Design principles

### Framework and provider independence

The core package does not require an agent framework, LLM provider, or embedding provider. Integrations can be implemented at the application boundary.

### Explicit interfaces

Storage, ranking, embedding, similarity, consolidation, and observability responsibilities are represented through interfaces or focused components. This makes custom implementations possible without changing unrelated parts of the library.

### Memory type should inform policy

Working, episodic, semantic, and procedural memories serve different roles. A single retention policy is unlikely to be appropriate for every application or every memory category.

### Retrieval priority is not memory existence

Decay affects how strongly a memory is prioritized. It should not be confused with deletion, archival, or unlearning.

### Feedback should be meaningful

Adaptive learning is only as useful as the feedback signal. Applications should avoid treating retrieval exposure alone as proof that a memory was useful.

### Provenance matters

Consolidated memories retain references to their source memory IDs. This makes it possible to understand where a generalized memory came from.

### Keep the core small

The project aims to keep provider-specific and framework-specific dependencies outside the core package. This reduces coupling and leaves integration choices to the application.

## Current limitations

The following boundaries are important when evaluating the current release:

- The only built-in memory-record backend is `InMemoryStore`.
- JSON and SQLite backends persist adaptive learning state, not ordinary memory records.
- No concrete embedding model or embedding-provider integration is bundled.
- No LLM-based consolidation provider is bundled.
- Dedicated LangChain, LlamaIndex, CrewAI, AutoGen, or PydanticAI adapters are not included in the core release.
- Adaptive lifecycle learning uses general memory lifecycle features; it is not query-conditioned semantic relevance learning.
- Lifecycle decay changes retrieval priority and does not automatically delete memories.
- The JSON adaptive-state backend is not a multi-writer coordination mechanism.
- The in-memory memory store is process-local and does not provide distributed persistence or thread-safety guarantees.

These boundaries are intentional areas for extension and future development, not capabilities that should be assumed to exist in the current package.

## Project structure

At the repository level, the project is organized around the Python package, tests, documentation, and project configuration.

```text
memory-on-steroids/
|
|-- src/
|   `-- memory_on_steroids/
|       |-- adaptive/
|       |-- consolidation/
|       |-- evaluation/
|       |-- lifecycle/
|       |-- models/
|       |-- observability/
|       |-- retrieval/
|       |-- storage/
|       |-- types/
|       |-- config.py
|       `-- __init__.py
|
|-- docs/
|-- tests/
|-- CONTRIBUTING.md
|-- LICENSE
|-- pyproject.toml
|-- README.md
`-- uv.lock
```

The exact contents of `docs/` and `tests/` may grow as the project develops.

## Roadmap

Memory on Steroids is under active development. Areas for future exploration include:

- [ ] Additional persistent memory-record storage backends.
- [ ] More retrieval and ranking strategies.
- [ ] More configurable, category-aware lifecycle policies.
- [ ] Stronger memory validation and contradiction handling.
- [ ] More advanced episodic-to-semantic consolidation workflows.
- [ ] Controlled forgetting, archival, and unlearning workflows.
- [ ] More adaptive feedback signals and learning strategies.
- [ ] Framework-specific integration packages or adapters.
- [ ] Broader evaluation datasets and benchmarks.
- [ ] Additional observability integrations.
- [ ] Production-oriented concurrency and persistence improvements.

The roadmap describes possible development directions. Items should not be interpreted as features already available in the current release.

## Contributing

Contributions, bug reports, design discussions, and documentation improvements are welcome.

Areas of interest include:

- Agent memory architectures.
- Cognitive architectures for language agents.
- Retrieval and ranking.
- Memory lifecycle management.
- Feedback-driven adaptation.
- Memory consolidation.
- Evaluation and benchmarking.
- Persistent memory systems.

Before contributing, please read [CONTRIBUTING.md](CONTRIBUTING.md).

For a code change, a useful contribution should include relevant tests and documentation updates. Please keep provider-specific integrations optional and avoid introducing unnecessary dependencies into the core package.

- **Issues and pull requests:** https://github.com/vichleet/memory-on-steroids
- **PyPI:** https://pypi.org/project/memory-on-steroids/

## References

1. **Cognitive Architectures for Language Agents (CoALA)** — Sumers et al.  
   https://arxiv.org/abs/2309.02427

2. **ReAct: Synergizing Reasoning and Acting in Language Models**  
   https://arxiv.org/abs/2210.03629

3. **Generative Agents: Interactive Simulacra of Human Behavior**  
   https://arxiv.org/abs/2304.03442

These works provide research context and inspiration. They should not be read as implying that every mechanism described in those papers is implemented in this package.

## Documentation

The repository's existing design documents provide additional context:

- [Cognitive Architecture](docs/COGNITIVE_ARCHITECTURE.md) — CoALA foundations and the four memory types.
- [Software Architecture](docs/ARCHITECTURE.md) — package modules and responsibilities.
- [Memory Lifecycle](docs/MEMORY_LIFECYCLE.md) — lifecycle concepts, retention, consolidation, and forgetting.
- [Adaptive Learning](docs/ADAPTIVE_LEARNING.md) — feedback-driven learning and adaptive-state persistence.
- [Design Decisions](docs/DESIGN_DECISIONS.md) — architectural principles and constraints.
- [Roadmap](docs/ROADMAP.md) — development directions.
- [Contributing](CONTRIBUTING.md) — development setup and contribution guidelines.

---

<p align="center">
  <strong>Memory on Steroids</strong>
  <br>
  Building better memory systems for adaptive AI agents.
  <br><br>
  <a href="https://pypi.org/project/memory-on-steroids/">PyPI</a> ·
  <a href="https://github.com/vichleet/memory-on-steroids">GitHub</a> ·
  <a href="https://arxiv.org/abs/2309.02427">CoALA Research</a>
</p>
