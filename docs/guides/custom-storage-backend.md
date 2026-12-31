# Building a Custom Storage Backend

Memory on Steroids separates memory-record persistence from retrieval and ranking. The built-in `InMemoryStore` is useful for development and tests, but its records are process-local and do not survive application restarts. A custom backend can provide durable storage using PostgreSQL, SQLite, a document database, or an application-specific service.

This guide explains the `MemoryStore` contract, the behavior expected by the rest of the package, a PostgreSQL implementation pattern, and the tests a backend should pass.

## 1. Understand the storage boundary

The storage layer is responsible for adding, reading, updating, deleting, listing, and structurally filtering `Memory` records.

It is not responsible for relevance ranking, lifecycle scoring, rank fusion, embeddings, LLM calls, or pagination after ranking. Those responsibilities belong to other components.

```mermaid
flowchart TD
    A[Application] --> B[RetrievalEngine]
    B --> C[MemoryStore interface]
    C --> D[Custom storage backend]
    D --> E[(Database or storage service)]
    B --> F[Rankers and lifecycle scoring]
    F --> G[Rank fusion and pagination]
    G --> H[Ordered Memory results]
```

`RetrievalEngine` depends on the `MemoryStore` abstraction. A custom backend can therefore replace `InMemoryStore` without changing the ranking algorithms.

## 2. Implement the MemoryStore interface

Import the interface and models:

```python
from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage import MemoryStore
```

`MemoryStore` is an abstract base class with six required methods:

```python
class MemoryStore(ABC):
    @abstractmethod
    def add(self, memory: Memory) -> None:
        ...

    @abstractmethod
    def get(self, memory_id: str) -> Memory | None:
        ...

    @abstractmethod
    def update(self, memory: Memory) -> None:
        ...

    @abstractmethod
    def delete(self, memory_id: str) -> bool:
        ...

    @abstractmethod
    def list(self) -> list[Memory]:
        ...

    @abstractmethod
    def search(self, query: MemoryQuery) -> list[Memory]:
        ...
```

A concrete backend must implement all six methods before it can be instantiated.

| Method | Expected behavior |
| --- | --- |
| `add(memory)` | Store a new record. Duplicate IDs raise `ValueError`, matching `InMemoryStore`. |
| `get(memory_id)` | Return a `Memory`, or `None` if it does not exist. |
| `update(memory)` | Replace an existing record. Missing IDs raise `KeyError`. |
| `delete(memory_id)` | Return `True` if deleted, otherwise `False`. |
| `list()` | Return all records as a list. |
| `search(query)` | Return records matching supported structured filters. |

These semantics are important for compatibility with the built-in store and the other package components.

## 3. Preserve the complete Memory model

A backend must persist the complete `Memory` record, not only its content.

| Field | Type | Storage consideration |
| --- | --- | --- |
| `id` | `str` | Unique record identifier. Default IDs are UUID strings. |
| `content` | `str` | Required memory text. |
| `memory_type` | `MemoryType` | Persist `.value`; reconstruct the enum on read. |
| `importance` | `float` | Value in `[0, 1]`. |
| `access_count` | `int` | Non-negative integer. |
| `last_accessed_at` | `datetime \| None` | Nullable, timezone-aware timestamp. |
| `decay_rate` | `float \| None` | Nullable finite, non-negative value. |
| `created_at` | `datetime` | Timezone-aware creation timestamp. |
| `updated_at` | `datetime` | Timezone-aware update timestamp. |
| `metadata` | `dict[str, Any]` | Structured application metadata. |
| `source` | `str \| None` | Nullable source label. |

Use the `Memory` constructor when reconstructing records. It validates important invariants, including content, memory type, importance, access count, decay rate, and timezone-aware timestamps.

### Enum serialization

Persist `memory.memory_type.value`, not the Python enum object. Reconstruct it with:

```python
from memory_on_steroids.types import MemoryType

memory_type = MemoryType(row["memory_type"])
```

If the database contains an unknown enum value, fail clearly instead of silently assigning another type.

### Datetime serialization

Use timezone-aware timestamps consistently. PostgreSQL `TIMESTAMPTZ` is appropriate for `created_at`, `updated_at`, and `last_accessed_at`. Do not strip timezone information when loading records.

### Metadata serialization

Define which metadata values your backend supports. JSONB is a useful choice for PostgreSQL, but arbitrary Python objects are not automatically JSON serializable. Validate or normalize metadata before persistence.

## 4. Match InMemoryStore behavior

### Defensive copies

`InMemoryStore` deep-copies records when adding, getting, updating, listing, and searching. This prevents callers from mutating internal store state through returned objects.

For compatibility, return independent `Memory` objects. A database-backed implementation naturally reconstructs a new object for each read. If you use an in-process cache, copy cached models before returning them.

```python
record = store.get(memory_id)

if record is not None:
    record.content = "Changed locally"

# The stored record should remain unchanged until update() is called.
store.update(record)
```

### Add

`add()` should validate the input, insert the complete record, enforce unique IDs, and raise `ValueError` for a duplicate ID. It should not silently overwrite an existing record.

### Get

Return `None` when an ID is absent. Do not raise `KeyError` for an ordinary not-found read.

### Update

`update()` replaces the stored record with the supplied `Memory`. It is not a partial-update API.

```python
record = store.get(memory_id)

if record is not None:
    record.update(
        content="The deployment checklist now includes a rollback step.",
        metadata={"topic": "deployment", "reviewed": True},
    )
    store.update(record)
```

`Memory.update()` replaces metadata when a new mapping is supplied; it does not merge keys into the old metadata dictionary. The backend should persist the supplied `Memory` object as-is.

### Delete

Return `True` when a record is deleted and `False` when the ID does not exist. Repeated deletion should return `False` after the first successful deletion.

### List

Return all records. The interface does not define a stable ordering contract for `list()`. If your backend chooses an order, document it and keep it deterministic where practical.

## 5. Implement MemoryQuery filters

A `MemoryQuery` contains the following fields:

| Field | Purpose |
| --- | --- |
| `query` | Query text available to the retrieval and ranking pipeline. |
| `memory_type` | Exact memory-type filter. |
| `source` | Exact source filter. |
| `metadata` | Exact metadata key/value filters. |
| `created_after` | Inclusive lower creation-time bound. |
| `created_before` | Inclusive upper creation-time bound. |
| `limit` | Retrieval pagination field. |
| `offset` | Retrieval pagination field. |

The built-in `InMemoryStore.search()` applies `memory_type`, `source`, `metadata`, `created_after`, and `created_before`.

### Memory type and source

Match the exact memory type and source when supplied. A `None` filter means no restriction on that field.

### Metadata

Every supplied key/value pair must match. A missing key must not match an expected value of `None`.

```python
all(
    key in memory.metadata and memory.metadata[key] == expected_value
    for key, expected_value in query.metadata.items()
)
```

This is exact equality, not substring matching, partial matching, or a general nested-query language.

### Timestamp boundaries

The built-in store uses inclusive comparisons:

```python
memory.created_at >= query.created_after
memory.created_at <= query.created_before
```

`MemoryQuery` validates that supplied timestamps are timezone-aware and that `created_after` is not later than `created_before`.

### Query text and pagination

`InMemoryStore.search()` does not perform text search on `query`. Query text is intended for ranking strategies.

It also does not apply `limit` or `offset`. `RetrievalEngine` applies pagination after ranking and fusion. A custom backend should not prematurely truncate candidates when used through the standard retrieval engine.

## 6. PostgreSQL design

The package does not include a PostgreSQL backend or a database-driver dependency. The following design uses Psycopg 3 as an application-level dependency.

Install the driver and pool support in your application environment:

```powershell
uv add "psycopg[binary,pool]"
```

Or:

```powershell
python -m pip install "psycopg[binary,pool]"
```

These commands do not change the dependencies of Memory on Steroids itself.

### Suggested schema

```sql
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    importance DOUBLE PRECISION NOT NULL,
    access_count BIGINT NOT NULL,
    last_accessed_at TIMESTAMPTZ NULL,
    decay_rate DOUBLE PRECISION NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    source TEXT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_type
    ON memories (memory_type);

CREATE INDEX IF NOT EXISTS idx_memories_source
    ON memories (source);

CREATE INDEX IF NOT EXISTS idx_memories_created_at
    ON memories (created_at);

CREATE INDEX IF NOT EXISTS idx_memories_metadata
    ON memories USING GIN (metadata);
```

The ID column is `TEXT` because `Memory.id` is a string at the model boundary. The default ID format is UUID text, but a string column does not unnecessarily restrict custom IDs.

The GIN index can help with JSONB containment queries. Test the behavior for the metadata value types your application stores because JSONB containment and Python equality are not identical for every possible structure.

## 7. PostgreSQL backend implementation pattern

The following example uses a `psycopg_pool.ConnectionPool` supplied by the application. It implements the six storage methods and deliberately leaves text ranking and pagination to `RetrievalEngine`.

```python
from __future__ import annotations

import json
from typing import Any

from psycopg.rows import dict_row
from psycopg.errors import UniqueViolation
from psycopg_pool import ConnectionPool

from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage import MemoryStore
from memory_on_steroids.types import MemoryType


class PostgresMemoryStore(MemoryStore):
    def __init__(self, pool: ConnectionPool) -> None:
        if not isinstance(pool, ConnectionPool):
            raise TypeError("pool must be a ConnectionPool")
        self.pool = pool

    @staticmethod
    def _row_to_memory(row: dict[str, Any]) -> Memory:
        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        return Memory(
            id=row["id"],
            content=row["content"],
            memory_type=MemoryType(row["memory_type"]),
            importance=row["importance"],
            access_count=row["access_count"],
            last_accessed_at=row["last_accessed_at"],
            decay_rate=row["decay_rate"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=metadata,
            source=row["source"],
        )

    @staticmethod
    def _values(memory: Memory) -> tuple[Any, ...]:
        if not isinstance(memory, Memory):
            raise TypeError("memory must be a Memory instance")

        return (
            memory.id,
            memory.content,
            memory.memory_type.value,
            memory.importance,
            memory.access_count,
            memory.last_accessed_at,
            memory.decay_rate,
            memory.created_at,
            memory.updated_at,
            json.dumps(memory.metadata, allow_nan=False),
            memory.source,
        )

    def add(self, memory: Memory) -> None:
        values = self._values(memory)
        try:
            with self.pool.connection() as connection:
                connection.execute(
                    """
                    INSERT INTO memories (
                        id, content, memory_type, importance,
                        access_count, last_accessed_at, decay_rate,
                        created_at, updated_at, metadata, source
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s
                    )
                    """,
                    values,
                )
        except UniqueViolation as exc:
            raise ValueError(
                f"Memory with id {memory.id!r} already exists"
            ) from exc

    def get(self, memory_id: str) -> Memory | None:
        with self.pool.connection() as connection:
            row = connection.execute(
                "SELECT * FROM memories WHERE id = %s",
                (memory_id,),
                row_factory=dict_row,
            ).fetchone()

        return None if row is None else self._row_to_memory(row)

    def update(self, memory: Memory) -> None:
        values = self._values(memory)

        with self.pool.connection() as connection:
            cursor = connection.execute(
                """
                UPDATE memories
                SET content = %s,
                    memory_type = %s,
                    importance = %s,
                    access_count = %s,
                    last_accessed_at = %s,
                    decay_rate = %s,
                    created_at = %s,
                    updated_at = %s,
                    metadata = %s::jsonb,
                    source = %s
                WHERE id = %s
                """,
                (
                    memory.content,
                    memory.memory_type.value,
                    memory.importance,
                    memory.access_count,
                    memory.last_accessed_at,
                    memory.decay_rate,
                    memory.created_at,
                    memory.updated_at,
                    json.dumps(memory.metadata, allow_nan=False),
                    memory.source,
                    memory.id,
                ),
            )

            if cursor.rowcount == 0:
                raise KeyError(memory.id)

    def delete(self, memory_id: str) -> bool:
        with self.pool.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE id = %s",
                (memory_id,),
            )
        return cursor.rowcount > 0

    def list(self) -> list[Memory]:
        with self.pool.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM memories ORDER BY created_at, id",
                row_factory=dict_row,
            ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def search(self, query: MemoryQuery) -> list[Memory]:
        if not isinstance(query, MemoryQuery):
            raise TypeError("query must be a MemoryQuery instance")

        clauses: list[str] = []
        params: list[Any] = []

        if query.memory_type is not None:
            clauses.append("memory_type = %s")
            params.append(query.memory_type.value)

        if query.source is not None:
            clauses.append("source = %s")
            params.append(query.source)

        if query.created_after is not None:
            clauses.append("created_at >= %s")
            params.append(query.created_after)

        if query.created_before is not None:
            clauses.append("created_at <= %s")
            params.append(query.created_before)

        if query.metadata:
            clauses.append("metadata @> %s::jsonb")
            params.append(json.dumps(query.metadata, allow_nan=False))

        sql = "SELECT * FROM memories"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at, id"

        # Do not apply query text, limit, or offset here. The standard
        # RetrievalEngine ranks the complete candidate set and paginates
        # after ranking and fusion.

        with self.pool.connection() as connection:
            rows = connection.execute(
                sql,
                params,
                row_factory=dict_row,
            ).fetchall()

        return [self._row_to_memory(row) for row in rows]
```

### Important implementation notes

This is a reference pattern, not a drop-in production adapter. Before using it:

1. Create and open the connection pool in application startup code, and close it during shutdown.
2. Confirm the installed Psycopg version supports the `row_factory` argument used above.
3. Validate metadata values as JSON-compatible data. `json.dumps(..., allow_nan=False)` rejects NaN and infinity but does not serialize arbitrary Python objects.
4. Test JSONB containment for the metadata structures your application uses.
5. Add pool sizing, connection timeouts, retry policy, health checks, and operational logging.
6. Decide how concurrent updates should be handled. The interface has no version or compare-and-swap argument.
7. Translate only a unique-key violation into `ValueError`. Do not convert unrelated database failures into duplicate-ID errors.

All values are passed as SQL parameters. Do not interpolate user-provided values into SQL strings. The `search()` method joins only fixed predicate fragments selected by application code.

## 8. Test the custom backend

A backend should pass behavioral tests, not just database connectivity tests.

### CRUD tests

```python
import pytest

from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType


def test_add_and_get(store):
    memory = Memory(
        content="The project uses PostgreSQL.",
        memory_type=MemoryType.SEMANTIC,
    )

    store.add(memory)
    loaded = store.get(memory.id)

    assert loaded is not None
    assert loaded.id == memory.id
    assert loaded.content == memory.content
    assert loaded.memory_type == memory.memory_type


def test_duplicate_add_raises_value_error(store):
    memory = Memory(
        content="A memory record",
        memory_type=MemoryType.EPISODIC,
    )
    store.add(memory)

    with pytest.raises(ValueError):
        store.add(memory)


def test_update_missing_memory_raises_key_error(store):
    memory = Memory(
        content="Not stored",
        memory_type=MemoryType.EPISODIC,
    )

    with pytest.raises(KeyError):
        store.update(memory)


def test_delete_returns_boolean(store):
    memory = Memory(
        content="Delete this record",
        memory_type=MemoryType.EPISODIC,
    )
    store.add(memory)

    assert store.delete(memory.id) is True
    assert store.delete(memory.id) is False
```

The `store` fixture should create an isolated backend for each test. Use a dedicated test database or isolated schema for database tests. Never run destructive tests against production data.

### Defensive-copy test

```python
def test_get_returns_independent_record(store):
    memory = Memory(
        content="Original content",
        memory_type=MemoryType.SEMANTIC,
    )
    store.add(memory)

    loaded = store.get(memory.id)
    assert loaded is not None
    loaded.content = "Local unpersisted change"

    again = store.get(memory.id)
    assert again is not None
    assert again.content == "Original content"
```

Also test nested metadata. A shallow copy is not sufficient if callers can mutate nested dictionaries or lists and thereby change stored state.

### Filter tests

Test each supported filter independently and in combination:

- Memory type.
- Source.
- Multiple metadata key/value filters.
- Missing metadata keys.
- A metadata value explicitly set to `None`.
- Inclusive `created_after` boundary.
- Inclusive `created_before` boundary.
- Both time bounds together.

Use fixed timezone-aware timestamps rather than wall-clock time.

### Retrieval integration

A custom store should work with the standard engine:

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine

retrieval = RetrievalEngine(store=store)

results = retrieval.retrieve(
    query="database",
    memory_type=MemoryType.SEMANTIC,
    limit=5,
)
```

Also test with a ranker. The backend should return the complete filtered candidate set so ranking can occur before pagination.

### Shared conformance tests

If you maintain multiple storage backends, keep a common set of contract tests and run them against every backend fixture. This prevents behavior from drifting between `InMemoryStore`, PostgreSQL, and other implementations.

## 9. Production considerations

### Indexing

Index fields used frequently in filters: `id`, `memory_type`, `source`, and `created_at`. Consider a GIN index for JSONB metadata when query patterns justify it. Measure query plans and write overhead before adding indexes.

### Connection pooling

Use a bounded connection pool in application servers. Creating a new database connection for every operation can become expensive under load.

### Transactions

Give each write operation a clear transaction boundary. Workflows involving several records need an explicit transaction design at the application or backend layer.

### Concurrent updates

The `update(memory)` method does not include an expected version. A simple backend may use last-write-wins behavior, but concurrent updates can overwrite each other. If that is unacceptable, introduce optimistic concurrency control in a deliberate extension to the interface.

### Large result sets

`list()` and `search()` return Python lists. The current interface does not define streaming, cursor pagination, or asynchronous iteration. Large deployments should account for memory use and database query cost.

### Schema migrations

Manage database schema changes independently from the Python package. `CREATE TABLE IF NOT EXISTS` does not migrate an existing schema.

## 10. Common mistakes

| Mistake | Why it is a problem | Better approach |
| --- | --- | --- |
| Returning shared mutable objects | Callers can mutate stored state without `update()`. | Return independent records. |
| Dropping optional fields | Lifecycle and application behavior can change after reload. | Persist every `Memory` field. |
| Saving enum objects directly | Serialization may fail or become unstable. | Persist `memory_type.value`. |
| Removing timezone information | Lifecycle calculations can fail or become incorrect. | Preserve aware timestamps. |
| Using exclusive timestamp bounds | Differs from built-in behavior. | Use inclusive comparisons. |
| Applying `limit` in `search()` | Ranking may see only truncated candidates. | Paginate after ranking and fusion. |
| Treating `query` as mandatory full-text search | Changes standard store semantics. | Keep filtering separate from ranking. |
| Merging metadata in `update()` | Differs from replacing the supplied record. | Persist the supplied `Memory` as-is. |
| Converting every SQL error to `ValueError` | Hides operational failures. | Translate only duplicate-key errors. |

## 11. When to build a custom backend

A custom backend is useful when an application needs durable records, shared access across processes, database-level tenancy or access control, structured metadata queries, or existing database operations such as backup and restore.

Keep the backend focused on persistence and candidate selection. Reuse the package's retrieval, ranking, lifecycle, and consolidation components where their contracts fit.

## Related documentation

- [Storage](../core/storage.md): built-in storage behavior and `MemoryStore`.
- [Retrieval](../core/retrieval.md): how the retrieval engine calls the store.
- [Ranking](../core/ranking.md): ranking candidates after storage filtering.
- [Consolidation](../core/consolidation.md): persisting consolidated semantic memories.
- [Architecture](../ARCHITECTURE.md): package component boundaries.
