# Quickstart

This tutorial introduces the main Memory on Steroids workflow:

1. Create a memory store.
2. Add structured memories.
3. Retrieve memories using lexical ranking.
4. Filter memories by type or metadata.
5. Update a memory safely.

The examples use the built-in `InMemoryStore` and `BM25Ranker`. They do not require an LLM, an embedding service, or an agent framework.

## 1. Create a project

If you have not installed the package yet, follow the [Installation guide](installation.md).

Create a Python file named `quickstart.py` in your project.

## 2. Import the components

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType
```

The package uses the distribution name `memory-on-steroids` for installation and the import name `memory_on_steroids` in Python.

## 3. Create a memory store

```python
store = InMemoryStore()
```

`InMemoryStore` keeps memory records in the current Python process. It is useful for getting started, tests, and applications that manage persistence elsewhere.

Memory records in this store are not persisted across application restarts.

## 4. Create and add memories

A `Memory` contains content and a required memory type. Other fields, such as importance, metadata, and source, are optional.

```python
memories = [
    Memory(
        content="The user prefers Python for backend development.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        source="user_profile",
        metadata={"topic": "programming", "confidence": "high"},
    ),
    Memory(
        content="The user debugged a database connection timeout yesterday.",
        memory_type=MemoryType.EPISODIC,
        importance=0.7,
        source="conversation",
        metadata={"topic": "database"},
    ),
    Memory(
        content="To investigate a connection timeout, check network access, credentials, and database availability.",
        memory_type=MemoryType.PROCEDURAL,
        importance=0.8,
        source="troubleshooting_guide",
        metadata={"topic": "database"},
    ),
    Memory(
        content="The current task is to prepare a release checklist.",
        memory_type=MemoryType.WORKING,
        importance=0.6,
        source="active_task",
        metadata={"topic": "project"},
    ),
]

for memory in memories:
    store.add(memory)
```

Each memory receives a generated UUID string as its `id`, along with creation and update timestamps.

You can retrieve a record by ID:

```python
memory = store.get(memories[0].id)

if memory is not None:
    print(memory.content)
```

`get()` returns `None` when the ID does not exist.

## 5. Retrieve memories with BM25

Create a `RetrievalEngine` with the store and a lexical ranker:

```python
ranker = BM25Ranker()
retriever = RetrievalEngine(
    store=store,
    ranker=ranker,
)

results = retriever.retrieve(
    query="database connection timeout",
    limit=3,
)

for memory in results:
    print(f"[{memory.memory_type}] {memory.content}")
```

The retrieval pipeline:

1. Builds a structured `MemoryQuery`.
2. Asks the store for candidates matching the supplied filters.
3. Passes those candidates to the configured ranker.
4. Applies offset and limit to the ranked results.

BM25 is a lexical ranker. It scores term overlap and document length; it does not understand semantic similarity in the way an embedding-based model can.

## 6. Filter by memory type

You can restrict retrieval to one memory category:

```python
procedural_memories = retriever.retrieve(
    query="database timeout troubleshooting",
    memory_type=MemoryType.PROCEDURAL,
)

for memory in procedural_memories:
    print(memory.content)
```

The store applies the memory-type filter before the ranker sees the candidates.

## 7. Filter by source or metadata

Filter by the `source` field:

```python
conversation_memories = retriever.retrieve(
    query="database connection",
    source="conversation",
)
```

Filter by metadata using exact key-value matches:

```python
database_memories = retriever.retrieve(
    query="database",
    metadata={"topic": "database"},
)
```

The built-in `InMemoryStore` supports exact metadata matching. It does not interpret the text query or perform ranking. Text ranking is performed by the configured ranker in `RetrievalEngine`.

## 8. Paginate ranked results

`offset` and `limit` are applied after ranking and rank fusion:

```python
first_page = retriever.retrieve(
    query="database",
    limit=2,
    offset=0,
)

second_page = retriever.retrieve(
    query="database",
    limit=2,
    offset=2,
)
```

This means the engine ranks the filtered candidate set before selecting the requested result window.

## 9. Update a memory

The store returns independent copies of memory records. If you modify a retrieved object, explicitly pass it back to `store.update()` to persist the change within the store.

```python
memory = store.get(memories[0].id)

if memory is not None:
    memory.update(
        content="The user prefers Python for backend and automation projects.",
        metadata={
            "topic": "programming",
            "confidence": "high",
        },
    )
    store.update(memory)
```

`Memory.update()` replaces the metadata dictionary when new metadata is supplied. It does not merge the supplied keys into the existing dictionary.

You can record an access and then update the stored record:

```python
memory = store.get(memories[0].id)

if memory is not None:
    memory.record_access()
    store.update(memory)
```

`record_access()` increments `access_count` and updates `last_accessed_at`.

## 10. Delete a memory

Delete a record by ID:

```python
deleted = store.delete(memories[3].id)
print(deleted)  # True when the record existed
```

The method returns `False` when no record with that ID exists.

## 11. Complete example

The following is a compact end-to-end example. Save it as `quickstart.py` and run it with the Python environment where the package is installed.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


store = InMemoryStore()

store.add(
    Memory(
        content="BM25 is a lexical ranking algorithm used in information retrieval.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        source="technical_notes",
    )
)
store.add(
    Memory(
        content="The application encountered a database connection timeout.",
        memory_type=MemoryType.EPISODIC,
        importance=0.7,
        source="application_log",
    )
)
store.add(
    Memory(
        content="Check database availability and network connectivity when investigating a connection timeout.",
        memory_type=MemoryType.PROCEDURAL,
        importance=0.8,
        source="runbook",
    )
)

retriever = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)

results = retriever.retrieve(
    query="database connection timeout",
    limit=2,
)

for index, memory in enumerate(results, start=1):
    print(f"{index}. {memory.content}")
    print(f"   Type: {memory.memory_type.value}")
    print(f"   Importance: {memory.importance}")
```

## 12. What this quickstart does not cover

This tutorial demonstrates basic storage, filtering, lexical ranking, and CRUD operations. It does not configure:

- semantic ranking with an embedding provider;
- multiple rankers and weighted rank fusion;
- lifecycle scoring or adaptive lifecycle learning;
- memory consolidation;
- retrieval evaluation;
- observability observers;
- durable storage for ordinary memory records.

Those capabilities are covered in the detailed guides linked from the [documentation index](../README.md) and the corresponding core documentation.

## Next steps

- Read [Configuration](configuration.md) for the main configuration objects and defaults.
- Learn about [Memory Lifecycle](../MEMORY_LIFECYCLE.md).
- Explore [Adaptive Learning](../ADAPTIVE_LEARNING.md).
- Read [Architecture](../ARCHITECTURE.md) to understand the complete retrieval and memory-management pipeline.
