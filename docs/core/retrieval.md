# Retrieval

The retrieval layer coordinates candidate selection, optional relevance ranking, optional lifecycle ranking, rank fusion, and pagination.

It is deliberately separate from memory-record storage. A store answers which records satisfy structural filters. Rankers order those records according to a retrieval signal. The retrieval engine coordinates the process and returns the final ordered list.

This document describes the retrieval implementation in version `0.1.0`.

## Responsibilities and boundaries

The retrieval package contains these components:

| Component | Responsibility |
| --- | --- |
| `MemoryRanker` | Abstract contract for a component that orders memories for a query. |
| `BM25Ranker` | Lexical ranking using BM25 term statistics. |
| `EmbeddingProvider` | Abstract contract for producing text embeddings. |
| `SemanticRanker` | Semantic ranking using cosine similarity between query and memory embeddings. |
| `RankFusion` | Combines one or more ranked lists using weighted Reciprocal Rank Fusion (RRF). |
| `RetrievalEngine` | Applies store filters, runs configured rankers, optionally obtains lifecycle scores, fuses rankings, and paginates. |

The package does not ship a concrete embedding model or embedding service. Applications provide an `EmbeddingProvider` implementation if they want semantic ranking.

Retrieval does not itself create memories, persist records, or update the memory lifecycle. It returns `Memory` objects supplied by the configured store and ranking components.

## Retrieval pipeline

The engine follows this sequence:

1. Emit `retrieval.started` when an event emitter is configured.
2. Build a `MemoryQuery` containing the structural filters.
3. Ask the configured `MemoryStore` for matching candidates.
4. Run each configured relevance ranker against the same filtered candidate list.
5. If a `LifecycleEngine` is configured, calculate lifecycle scores and create a lifecycle-ordered list.
6. Fuse all available ranking lists using `RankFusion`.
7. Apply `offset` and `limit` to the fused result.
8. Emit `retrieval.completed` with duration and result count.
9. Return the final list.

```mermaid
flowchart TD
    A[retrieve query and filters] --> B[Build MemoryQuery]
    B --> C[MemoryStore.search]
    C --> D{Configured relevance rankers?}
    D -->|Yes| E[Run each ranker]
    D -->|No| F{Lifecycle engine configured?}
    E --> F
    F -->|Yes| G[Calculate lifecycle scores]
    F -->|No| H{Any rankings available?}
    G --> H
    H -->|Yes| I[Weighted RRF fusion]
    H -->|No| J[Keep store result order]
    I --> K[Apply offset and limit]
    J --> K
    K --> L[Return memories]
```

The filters are applied before ranking. Pagination is applied after ranking and fusion. This ordering matters: the engine ranks the full filtered candidate set rather than ranking only a pre-paginated subset.

## RetrievalEngine

### Constructor

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine

RetrievalEngine(
    store: MemoryStore,
    ranker: MemoryRanker | None = None,
    lifecycle_engine: LifecycleEngine | None = None,
    rank_fusion: RankFusion | None = None,
    rankers: list[MemoryRanker] | None = None,
    ranking_weights: list[float] | None = None,
    event_emitter: EventEmitter | None = None,
)
```

Parameters:

- `store`: required `MemoryStore` implementation.
- `ranker`: optional single `MemoryRanker`, retained as a convenient configuration for one ranker.
- `lifecycle_engine`: optional lifecycle scoring engine. When supplied, its ranking becomes another input to fusion.
- `rank_fusion`: optional `RankFusion` instance. The engine creates a default `RankFusion()` when omitted.
- `rankers`: optional list of relevance rankers. Use this when combining multiple relevance methods.
- `ranking_weights`: optional list of non-negative weights, one for each configured relevance ranker and one additional weight for the lifecycle ranking when lifecycle ranking is enabled.
- `event_emitter`: optional `EventEmitter` for retrieval lifecycle events.

Do not provide both `ranker` and `rankers`. The constructor raises `ValueError` if both are supplied. The store, rankers, rank-fusion object, and event emitter are type-checked against their respective interfaces/classes.

When `ranker` is supplied, the engine stores it internally as a one-element ranker list. When `rankers` is supplied, it uses that list. When neither is supplied, there are no relevance rankers.

The expected number of `ranking_weights` is:

```text
number of relevance rankers + 1 if lifecycle_engine is configured
```

Weights must be numeric, finite, and non-negative. Boolean values are rejected even though Python treats `bool` as a subclass of `int`.

### `retrieve()`

```python
retrieve(
    query: str = "",
    memory_type: MemoryType | None = None,
    source: str | None = None,
    metadata: dict[str, Any] | None = None,
    created_after: datetime | None = None,
    created_before: datetime | None = None,
    limit: int | None = None,
    offset: int = 0,
    *,
    now: datetime | None = None,
    agent_id: str | None = None,
) -> list[Memory]
```

Arguments:

- `query`: text passed to each relevance ranker. The storage layer does not interpret this field as a full-text search request.
- `memory_type`: optional memory-type filter.
- `source`: optional exact source filter.
- `metadata`: optional metadata key/value filters. The behavior of these filters is determined by the configured store; `InMemoryStore` uses exact equality for each supplied key.
- `created_after`: optional lower creation-time bound, interpreted by the store.
- `created_before`: optional upper creation-time bound, interpreted by the store.
- `limit`: maximum number of returned memories. `None` means no limit.
- `offset`: number of items to skip from the final ordered result.
- `now`: keyword-only timestamp used for lifecycle scoring. If lifecycle ranking is enabled and this is omitted, the engine uses the current UTC time. A supplied timestamp must be timezone-aware.
- `agent_id`: keyword-only identifier passed to lifecycle scoring. Adaptive lifecycle strategies may require it.

The engine constructs a `MemoryQuery` with `limit=None` and `offset=0`, then delegates filtering to the store. It applies pagination itself after ranking and fusion.

### Behavior without rankers

If no relevance rankers and no lifecycle engine are configured, no ranking list is generated. The engine preserves the order returned by the store and applies pagination to that list.

This means that a plain `RetrievalEngine(store)` is a filtered retrieval and pagination coordinator, not a relevance search engine.

### Behavior with one or more rankers

Every configured ranker receives the same query string and the same filtered candidate list:

```python
ranking = ranker.rank(query, filtered_memories)
```

Each ranker is expected to return a list of `Memory` objects ordered from most relevant to least relevant. The engine does not define a numeric score interface; rank position is the signal consumed by RRF.

A custom ranker should not mutate the candidate memories or rely on a particular ordering from the store. It should return a complete and valid ranking for the candidates it chooses to rank. If a ranker returns only a subset, memories absent from that ranking can still appear through other ranking lists, but receive no contribution from the omitted ranking.

## Built-in rankers

### BM25Ranker

`BM25Ranker` provides lexical ranking based on the BM25 scoring function.

```python
from memory_on_steroids.retrieval.bm25 import BM25Ranker

ranker = BM25Ranker(k1=1.5, b=0.75)
```

Parameters:

- `k1`: positive, finite numeric parameter controlling term-frequency saturation. The default is `1.5`.
- `b`: finite numeric parameter in the inclusive range `[0, 1]`, controlling document-length normalization. The default is `0.75`.

Booleans are rejected for both parameters. Invalid types raise `TypeError`; out-of-range or non-finite values raise `ValueError`.

#### Tokenization

The implementation lowercases text and extracts tokens using the regular expression `\w+`.

For example, punctuation is treated as a token boundary. The implementation does not include a stemming pipeline, language-specific analyzer, stop-word list, or configurable tokenizer.

#### Scoring

For each candidate memory, the ranker tokenizes its `content`, calculates term frequencies and document frequencies across the current candidate set, calculates inverse document frequency, and sums BM25 term scores for the query terms.

The implementation uses the following IDF form:

\[
\operatorname{IDF}(t) =
\ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)
\]

where:

- \(N\) is the number of candidate documents.
- \(n_t\) is the number of candidate documents containing term \(t\).

The term contribution is:

\[
\operatorname{score}(t,d) =
\operatorname{IDF}(t)
\cdot
\frac{f(t,d)(k_1+1)}
{f(t,d) + k_1\left(1-b+b\frac{|d|}{\operatorname{avgdl}}\right)}
\]

where \(f(t,d)\) is the term frequency in document \(d\), \(|d|\) is its token count, and `avgdl` is the average candidate-document length.

The final score is the sum of contributions for the distinct query terms. Memories are sorted by descending score. Python's stable sort preserves the incoming order when scores tie.

If all candidate documents tokenize to zero tokens, the ranker returns the incoming candidate list unchanged. If the candidate list itself is empty, it returns an empty list.

**Important:** BM25 statistics are calculated over the candidate memories passed to the ranker, not over a persistent global corpus. Consequently, changing the filters or candidate set can change the IDF values and the resulting order.

### EmbeddingProvider

`EmbeddingProvider` is an abstract interface. Implementations must provide:

```python
from abc import ABC, abstractmethod

class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, content: str) -> list[float]:
        ...

    @abstractmethod
    def embed_many(self, contents: list[str]) -> list[list[float]]:
        ...
```

`embed()` returns one embedding for a text string. `embed_many()` returns one embedding per input string and must preserve input order.

The library does not prescribe a model, embedding dimension, hosting provider, or batching strategy. The application is responsible for selecting and operating the embedding implementation.

### SemanticRanker

`SemanticRanker` uses an `EmbeddingProvider` and cosine similarity.

```python
from memory_on_steroids.retrieval.semantic import SemanticRanker

ranker = SemanticRanker(embedding_provider=my_embedding_provider)
```

The provider must be an instance of `EmbeddingProvider`.

For a non-empty query and non-empty candidate list, the ranker:

1. Embeds the query using `embed(query)`.
2. Collects each candidate's `content`.
3. Embeds those contents using `embed_many(contents)`.
4. Checks that the number of returned memory embeddings matches the number of candidates.
5. Computes cosine similarity between the query vector and each memory vector.
6. Sorts memories by descending similarity.

The cosine similarity is:

\[
\operatorname{cosine}(q,m) =
\frac{q \cdot m}{\|q\|\|m\|}
\]

The implementation rejects empty vectors, mismatched dimensions, and non-finite vector values. If either vector has zero norm, the similarity is `0.0`.

The ranker rejects an empty or whitespace-only query. It returns an empty list immediately when the candidate list is empty, without calling the embedding provider.

The ranker does not cache embeddings. A provider or application-level cache may be useful when the same memory content is ranked repeatedly.

## Combining ranking signals with RankFusion

`RankFusion` combines ordered lists using weighted Reciprocal Rank Fusion.

```python
from memory_on_steroids.retrieval.fusion import RankFusion

fusion = RankFusion(k=60)
```

`k` must be a non-negative integer. Boolean values are rejected. The default is `60`.

The combination method is:

```python
combine(
    rankings: list[list[Memory]],
    weights: list[float] | None = None,
) -> list[Memory]
```

When weights are omitted, every ranking receives weight `1.0`. When supplied, the weights list must have exactly one value per ranking. Every weight must be finite and non-negative; booleans are rejected.

For memory \(d\), the fused score is:

\[
\operatorname{RRF}(d) =
\sum_{r \in R(d)}
\frac{w_r}{k + \operatorname{rank}_r(d)}
\]

where:

- \(R(d)\) is the set of rankings containing memory \(d\).
- \(w_r\) is the weight assigned to ranking \(r\).
- \(\operatorname{rank}_r(d)\) is the one-based position of the memory in ranking \(r\).
- \(k\) is the RRF constant.

A memory can appear in some ranking lists and be absent from others. It is included in the fused output if it appears in at least one list. A memory appearing in multiple lists receives a contribution from each of those lists.

Duplicate memory IDs within a single ranking are rejected. The same memory ID appearing across different rankings is allowed and is merged into one output entry.

When fused scores tie, the stable ordering of the implementation preserves first-seen insertion order. This is useful to understand when interpreting equal-score results, but callers should not treat tie order as a separate relevance guarantee.

A zero weight removes that ranking's contribution to the fused score. If every ranking has zero weight, all fused scores are equal and the result follows first-seen insertion order.

## Combining lexical, semantic, and lifecycle rankings

A common configuration uses lexical relevance, semantic relevance, and lifecycle priority together.

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.semantic import SemanticRanker
from memory_on_steroids.retrieval.fusion import RankFusion

engine = RetrievalEngine(
    store=store,
    rankers=[
        BM25Ranker(),
        SemanticRanker(embedding_provider=embedding_provider),
    ],
    lifecycle_engine=lifecycle_engine,
    rank_fusion=RankFusion(k=60),
    ranking_weights=[1.0, 1.0, 0.5],
)

results = engine.retrieve(
    query="Which engineering colleges did I shortlist?",
    memory_type=None,
    limit=10,
    now=current_time,
    agent_id="agent-123",
)
```

In this example, the weight order matches the ranking-source order:

1. BM25 ranking.
2. Semantic ranking.
3. Lifecycle ranking.

The weights are illustrative, not universal defaults. They should be evaluated against the application's retrieval dataset and intended behavior.

When lifecycle ranking is enabled, `now` is optional and defaults to the current UTC time. `agent_id` is passed to the lifecycle engine. If the selected adaptive lifecycle strategy requires an agent identifier, provide one.

The lifecycle engine contributes an ordered list, not raw lifecycle scores, to RRF. The fusion layer combines rank positions rather than attempting to normalize BM25 scores, cosine similarities, and lifecycle scores onto one numeric scale.

## Pagination

Pagination is performed after all ranking sources have been fused:

```python
results = engine.retrieve(
    query="project architecture",
    limit=10,
    offset=20,
)
```

This returns up to ten items starting at position twenty in the final ordered list.

Applying pagination after ranking ensures that a ranker can consider the complete filtered candidate set before the page is selected. It also means retrieval may need to rank more candidates than are ultimately returned.

`limit` and `offset` validation is delegated to the `MemoryQuery` only for the values passed into it. The engine constructs that query with `limit=None` and `offset=0`, then uses Python slicing for the public `limit` and `offset` arguments. Applications should therefore pass sensible non-negative integer pagination values. The current `retrieve()` implementation does not separately validate these two arguments.

## Observability

When an `EventEmitter` is configured, retrieval emits two events:

- `retrieval.started`: emitted at the beginning of the call. Its metadata includes `query_length`.
- `retrieval.completed`: emitted after pagination. Its metadata includes `duration_ms` and `result_count`.

The completion event's `result_count` is the number of memories returned, not the number of candidates considered.

The engine measures elapsed time using `perf_counter()`. It does not currently emit a completion event from a `finally` block, so an exception during filtering, ranking, lifecycle scoring, or fusion can prevent `retrieval.completed` from being emitted.

See [Observability](observability.md) for the event system and observer contract.

## Implementing a custom ranker

A custom ranker subclasses `MemoryRanker` and implements `rank(query, memories)`.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.base import MemoryRanker


class MostImportantFirst(MemoryRanker):
    def rank(self, query: str, memories: list[Memory]) -> list[Memory]:
        return sorted(
            memories,
            key=lambda memory: memory.importance,
            reverse=True,
        )
```

Use it with the engine:

```python
engine = RetrievalEngine(
    store=store,
    ranker=MostImportantFirst(),
)

results = engine.retrieve(query="important project details", limit=5)
```

The example is a simple demonstration of the interface. It does not use the query string, and it is not a substitute for a relevance model.

A production ranker should:

- Accept the query string and a list of `Memory` candidates.
- Return a list of `Memory` instances in descending preference order.
- Define predictable behavior for an empty candidate list.
- Avoid mutating stored memory records.
- Handle malformed input deliberately.
- Avoid hidden assumptions about the store's ordering.
- Be deterministic where practical, especially if results are evaluated or cached.

If a ranker uses external services, account for network failures, rate limits, latency, retries, and provider costs at the application or provider layer.

## Practical considerations

### Candidate-set size

All relevance rankers receive the filtered candidate set. A large candidate set can increase lexical processing time and embedding cost. Apply useful structural filters before ranking when possible.

### Embedding cost and caching

`SemanticRanker` calls the provider for the query and candidate contents on each non-empty retrieval. It does not maintain an embedding cache. Applications with repeated retrievals should consider provider-side or application-side caching, while ensuring cached vectors are invalidated when memory content or the embedding model changes.

### BM25 corpus scope

BM25 document frequencies are computed from the current candidates. This makes the ranker self-contained and avoids maintaining a separate corpus index, but its statistics are query/filter-set dependent. It is not a persistent corpus-level search index.

### Score comparability

BM25 scores, cosine similarities, and lifecycle scores have different meanings and scales. The engine avoids directly adding those raw values. RRF uses rank positions, which makes heterogeneous ranking sources easier to combine. The relative influence of each source is controlled by its fusion weight.

### Ranking completeness

RRF can combine partial rankings. However, a ranker that omits candidates changes which memories receive contributions from that source. Decide whether custom rankers should return every candidate or a deliberately selected subset, and document that behavior.

### Determinism

The order returned by a store can affect ties. BM25 and semantic ranking use stable sorting, and RRF preserves first-seen insertion order for equal fused scores. If deterministic tie-breaking is important across storage backends, implement it explicitly in a custom ranker or a future ranking policy.

## Current limitations

In version `0.1.0`:

- The library includes BM25 and a semantic ranker abstraction, but no concrete embedding provider.
- BM25 computes statistics over the candidate set supplied to it rather than a persistent global corpus.
- Semantic embeddings are not cached by `SemanticRanker`.
- The retrieval engine has no built-in hybrid query parser, query rewriting, reranking model, or cross-encoder.
- The engine does not expose raw per-ranker scores or fused RRF scores in its return value.
- Pagination is performed in memory after ranking and fusion.
- The engine does not provide a database-backed retrieval index. Custom storage and ranking integrations are application responsibilities.

These are implementation boundaries, not claims that such capabilities are impossible to add.

## Related documentation

- [Storage](storage.md): memory-record storage and structural filtering.
- [Memory lifecycle](../concepts/memory-lifecycle.md): lifecycle strategies and memory priority.
- [Adaptive learning](adaptive-learning.md): learning lifecycle behavior from feedback.
- [Observability](observability.md): events emitted by retrieval and other components.
- [Custom ranker guide](../guides/custom-ranker.md): extending the ranking interface.
- [Evaluation guide](../guides/evaluation.md): measuring retrieval quality.
