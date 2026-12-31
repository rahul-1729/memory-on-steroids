# Building a Custom Ranker

Memory on Steroids separates memory storage from relevance ranking. A `MemoryStore` supplies the candidate memories, while one or more `MemoryRanker` implementations order those candidates for a query.

This guide explains the ranker interface, how to implement and test a custom ranking algorithm, and how to combine ranking strategies with `RetrievalEngine`.

## 1. What a ranker is responsible for

A ranker receives:

- A query string.
- A list of candidate `Memory` objects.

It returns a list of those memories in ranked order, with the most relevant item first.

```python
from abc import ABC, abstractmethod

from memory_on_steroids.models import Memory


class MemoryRanker(ABC):
    @abstractmethod
    def rank(self, query: str, memories: list[Memory]) -> list[Memory]:
        raise NotImplementedError
```

The interface is intentionally small. It does not prescribe a scoring formula, tokenization strategy, embedding model, or external service.

A ranker should generally:

1. Treat the input list as the candidate set it is ordering.
2. Return `Memory` instances, not IDs or score tuples.
3. Put the strongest match first.
4. Define deterministic tie behaviour where practical.
5. Avoid mutating the supplied `Memory` objects.
6. Handle an empty candidate list sensibly.

The current `RetrievalEngine` passes the query and filtered candidate list to each configured ranker. It does not itself calculate lexical or semantic relevance.

## 2. Built-in ranking components

The package includes a lexical ranker, a semantic ranker, an embedding-provider interface, and a rank-fusion implementation.

### BM25Ranker

`BM25Ranker` ranks memories using term overlap and BM25-style term weighting.

```python
from memory_on_steroids.retrieval.bm25 import BM25Ranker

ranker = BM25Ranker(k1=1.5, b=0.75)
```

Parameters:

| Parameter | Default | Meaning |
|---|---:|---|
| `k1` | `1.5` | Controls term-frequency saturation. Must be finite and greater than zero. |
| `b` | `0.75` | Controls document-length normalization. Must be finite and between zero and one, inclusive. |

The implementation lowercases text and tokenizes it with the regular expression `\w+`. It calculates term frequency, document frequency, inverse document frequency, and document-length normalization across the candidate memories supplied to that call.

A simple use:

```python
ranked_memories = ranker.rank(
    "database indexing",
    candidate_memories,
)
```

Important implementation characteristics:

- The query must be a non-empty string.
- `memories` must be a list containing `Memory` instances.
- An empty candidate list returns an empty list.
- If all candidate documents tokenize to zero tokens, the original candidate list is returned.
- The implementation ranks only the candidates passed to it. It does not maintain a corpus-wide index or statistics between calls.
- Tokenization is deliberately simple. It does not perform stemming, lemmatization, synonym expansion, or language-specific linguistic analysis.

BM25 is a useful baseline for exact terminology, names, identifiers, and technical phrases. It can miss semantically related content that uses different words.

### SemanticRanker

`SemanticRanker` compares embeddings of the query and each memory's content using cosine similarity.

It requires an implementation of `EmbeddingProvider`:

```python
from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, content: str) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def embed_many(self, contents: list[str]) -> list[list[float]]:
        raise NotImplementedError
```

The two methods have distinct purposes:

- `embed` generates one vector for the query.
- `embed_many` generates one vector for each memory content, preserving input order.

The package defines this interface but does not ship a concrete embedding provider or select an embedding model for you.

A provider and ranker can be wired like this:

```python
from memory_on_steroids.retrieval.embedding import EmbeddingProvider
from memory_on_steroids.retrieval.semantic import SemanticRanker


class MyEmbeddingProvider(EmbeddingProvider):
    def embed(self, content: str) -> list[float]:
        # Call your embedding model here.
        ...

    def embed_many(self, contents: list[str]) -> list[list[float]]:
        # Return vectors in exactly the same order as contents.
        ...


embedding_provider = MyEmbeddingProvider()
ranker = SemanticRanker(embedding_provider)

ranked_memories = ranker.rank(
    "How do database indexes improve query performance?",
    candidate_memories,
)
```

The ellipses are deliberate placeholders. Replace them with calls to your chosen local or hosted embedding model.

`SemanticRanker` checks that the provider is an `EmbeddingProvider`, that the returned number of memory embeddings matches the number of memories, and that each query-memory vector pair has matching, non-empty dimensions and finite values. A zero-norm vector receives a cosine similarity of `0.0`.

The ranker calculates embeddings on each call. The interface does not define a cache, persistent vector index, batching policy beyond `embed_many`, or provider retry behaviour. Those concerns belong in the provider or a separate infrastructure layer.

### RankFusion

When multiple rankers produce different orderings, `RankFusion` combines their rankings using weighted Reciprocal Rank Fusion (RRF).

```python
from memory_on_steroids.retrieval.fusion import RankFusion

fusion = RankFusion(k=60)
combined = fusion.combine(
    rankings=[
        lexical_results,
        semantic_results,
    ],
    weights=[1.0, 1.0],
)
```

For a memory appearing at rank \(r\) in a ranking with weight \(w\), its contribution is:

\[
\frac{w}{k+r}
\]

The final score is the sum of its contributions across all ranking lists:

\[
\operatorname{RRF}(m)=
\sum_{i=1}^{n}\frac{w_i}{k+r_i(m)}
\]

Ranks are one-based. A memory absent from a particular ranking receives no contribution from that ranking. The default `k` is `60`; it must be a non-negative integer. If weights are omitted, every ranking receives weight `1.0`.

Weights must be a list with exactly one finite, non-negative numeric value per ranking. Boolean values are rejected. Each individual ranking must not contain duplicate memory IDs.

RRF combines positions, not the original numeric scores from BM25 or cosine similarity. This makes it useful when rankers have incomparable score scales.

## 3. Implementing a custom ranker

The following example implements a simple importance-based ranker. It is useful for demonstrating the extension point, but importance alone is not query relevance. A production ranker should use signals appropriate to the retrieval task.

Create a class that inherits from `MemoryRanker` and implements `rank`.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.base import MemoryRanker


class ImportanceRanker(MemoryRanker):
    """Order candidate memories by their stored importance."""

    def rank(self, query: str, memories: list[Memory]) -> list[Memory]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not isinstance(memories, list):
            raise TypeError("memories must be a list")

        if not all(isinstance(memory, Memory) for memory in memories):
            raise TypeError("every item must be a Memory instance")

        # Python's sort is stable, so equal-importance memories retain
        # their relative order from the input list.
        return sorted(
            memories,
            key=lambda memory: memory.importance,
            reverse=True,
        )
```

Use it directly:

```python
ranker = ImportanceRanker()
ranked_memories = ranker.rank("project priorities", candidate_memories)
```

This implementation validates its inputs and returns a new list. It does not mutate the input list or the memories themselves.

### A query-aware custom ranker

For a more realistic example, the following ranker combines a simple lexical signal with stored importance. It is intentionally small and should be treated as an illustrative baseline, not as a replacement for a well-evaluated retrieval model.

```python
import re

from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.base import MemoryRanker


class LexicalImportanceRanker(MemoryRanker):
    def rank(self, query: str, memories: list[Memory]) -> list[Memory]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if not isinstance(memories, list):
            raise TypeError("memories must be a list")

        if not all(isinstance(memory, Memory) for memory in memories):
            raise TypeError("every item must be a Memory instance")

        query_terms = set(re.findall(r"\w+", query.lower()))

        def score(memory: Memory) -> float:
            content_terms = set(
                re.findall(r"\w+", memory.content.lower())
            )
            overlap = len(query_terms & content_terms)
            return overlap + 0.25 * memory.importance

        return sorted(memories, key=score, reverse=True)
```

This example uses set overlap, so repeated occurrences of a query term do not increase the lexical component. It also gives importance a small additive contribution. The coefficient `0.25` is an example choice, not a recommended universal value.

Before using a custom formula in production, define what its score means, test it against representative queries, and measure retrieval quality with an evaluation dataset.

## 4. Integrating rankers with RetrievalEngine

`RetrievalEngine` accepts either one ranker through `ranker` or multiple rankers through `rankers`. Do not provide both.

### One ranker

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine

retrieval = RetrievalEngine(
    store=memory_store,
    ranker=ImportanceRanker(),
)

results = retrieval.retrieve(
    query="project priorities",
    limit=5,
)
```

### Multiple rankers with fusion

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.retrieval.fusion import RankFusion

retrieval = RetrievalEngine(
    store=memory_store,
    rankers=[
        BM25Ranker(),
        SemanticRanker(embedding_provider),
        ImportanceRanker(),
    ],
    rank_fusion=RankFusion(k=60),
    ranking_weights=[1.0, 1.0, 0.25],
)

results = retrieval.retrieve(
    query="database performance improvements",
    limit=10,
)
```

The weights are passed in the same order as the configured rankers. Here, lexical and semantic ranking have equal weight, while importance has a lower contribution.

### How retrieval is executed

The current implementation follows this sequence:

1. Construct a `MemoryQuery` from the query and metadata filters.
2. Ask the configured `MemoryStore` to return filtered candidate memories.
3. Pass the same query and filtered candidate list to each configured ranker.
4. If a `LifecycleEngine` is configured, calculate lifecycle scores and create an additional ranking.
5. Fuse all available ranking lists using the configured `RankFusion`.
6. Apply `offset` and then `limit` to the fused result.

This means pagination occurs after ranking and fusion. The rankers see the complete filtered candidate set for that retrieval call, not just the requested page.

If no ranker and no lifecycle engine are configured, the engine preserves the order returned by the store and then applies pagination.

### Weights when lifecycle ranking is enabled

A lifecycle ranking is an additional ranking source. Therefore, `ranking_weights` must contain one weight for every configured ranker plus one for the lifecycle ranking.

For example, two custom rankers and a lifecycle engine require three weights:

```python
retrieval = RetrievalEngine(
    store=memory_store,
    rankers=[
        BM25Ranker(),
        ImportanceRanker(),
    ],
    lifecycle_engine=lifecycle_engine,
    ranking_weights=[1.0, 0.25, 0.5],
)
```

The third weight belongs to lifecycle ranking. When `ranking_weights` is omitted, `RankFusion` uses equal weights for all ranking lists.

Adaptive lifecycle scoring may also require `agent_id` at retrieval time, depending on the lifecycle strategy configured. See the lifecycle and adaptive-learning documentation for those requirements.

## 5. Testing a custom ranker

Test the ranker's contract, ordering, edge cases, and non-mutation behaviour.

A minimal pytest example:

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.base import MemoryRanker
from memory_on_steroids.types import MemoryType


def make_memory(content: str, importance: float) -> Memory:
    return Memory(
        content=content,
        memory_type=MemoryType.EPISODIC,
        importance=importance,
    )


def test_importance_ranker_orders_descending():
    memories = [
        make_memory("low priority", 0.2),
        make_memory("high priority", 0.9),
        make_memory("medium priority", 0.5),
    ]

    original_ids = [memory.id for memory in memories]

    ranker = ImportanceRanker()
    result = ranker.rank("priorities", memories)

    assert [memory.importance for memory in result] == [0.9, 0.5, 0.2]
    assert [memory.id for memory in memories] == original_ids
    assert result is not memories
```

Also test:

- Empty candidate list returns an empty list.
- Invalid query types are rejected according to your documented contract.
- Invalid candidate container or non-`Memory` items are rejected.
- Equal scores have predictable tie behaviour.
- The input list is not reordered in place.
- The ranker does not modify memory content, metadata, or other fields.
- The output contains only valid candidate memories and does not introduce duplicates.

For query-aware rankers, add cases where the expected order is clear, including no-term-overlap queries and ties.

### Testing integration with RetrievalEngine

A ranker can be tested independently and then tested through the engine:

```python
def test_retrieval_engine_uses_custom_ranker(memory_store):
    first = make_memory("first", 0.1)
    second = make_memory("second", 0.9)

    memory_store.add(first)
    memory_store.add(second)

    engine = RetrievalEngine(
        store=memory_store,
        ranker=ImportanceRanker(),
    )

    results = engine.retrieve(query="anything")

    assert [memory.id for memory in results] == [
        second.id,
        first.id,
    ]
```

This test assumes `memory_store` is a fixture implementing the `MemoryStore` interface and that the two memories are the only candidates returned by the store.

For a multi-ranker integration test, verify the resulting order using known rank lists and weights. Avoid asserting a particular order without calculating the expected RRF contributions.

## 6. Design considerations

### Ranking quality and evaluation

A ranker that produces a plausible ordering is not necessarily a good ranker. Evaluate it using representative queries and labelled relevant-memory sets.

The package's evaluation module provides `RetrievalEvaluator` and metrics including precision at k, recall at k, normalized discounted cumulative gain at k, and reciprocal rank. Use those metrics to compare a baseline ranker with a custom implementation.

Evaluation data should reflect the actual agent task. A ranker for recalling user preferences may need different relevance criteria from a ranker for retrieving technical project notes.

### Score calibration and fusion

RRF avoids directly adding scores from different algorithms. It combines rank positions instead. This is useful when one ranker produces BM25 scores and another produces cosine similarities.

Weights still matter. A large weight gives a ranking source more influence, but weights should be selected through evaluation rather than intuition alone. A zero weight is valid and removes that source's contribution from the fused score.

### Candidate-set dependence

The built-in BM25 implementation calculates document statistics from the candidate memories passed to each call. Its scores and ordering can therefore change when the candidate set changes.

The semantic ranker embeds the query and candidate contents for each call. For large candidate sets, consider a provider that supports efficient batching and an external vector index or caching layer. Those facilities are not implemented by `SemanticRanker` itself.

### Latency and external services

A custom ranker may call a local model, hosted embedding API, database, or other service. Consider:

- Request latency and timeout policy.
- Rate limits and retry behaviour.
- Batch size and concurrency.
- Caching and cache invalidation.
- Data residency and whether memory content may be sent to a third party.
- Failure behaviour when a dependency is unavailable.
- Observability of ranking latency and errors.

The `MemoryRanker` interface does not prescribe these policies. Implement them in the ranker or its provider, and document the behaviour clearly.

### Determinism

If a ranker is used in an agent's memory-retrieval path, unstable ordering can make agent behaviour difficult to reproduce. Use deterministic tie-breaking where possible. For example, sort by score first and then by a stable secondary key such as `memory.id`.

Be aware that the built-in BM25 and semantic rankers sort by score descending. Python's stable sort preserves the incoming order for equal scores, so tie order can depend on the candidate order supplied by the store.

### Keep ranking separate from lifecycle

Relevance and lifecycle value are different signals:

- Relevance estimates how well a memory matches the current query.
- Lifecycle scoring estimates how strongly a memory should be retained or prioritized based on lifecycle features and policy.

`RetrievalEngine` can combine a lifecycle ranking with relevance rankers through RRF. Keeping these responsibilities separate makes each strategy easier to test and evaluate.

## 7. Current boundaries

The current ranking implementation provides extension points, not a complete search infrastructure.

| Capability | Current status |
|---|---|
| Custom ranker interface | Available through `MemoryRanker` |
| BM25 lexical ranker | Included |
| Semantic ranker | Included |
| Concrete embedding model/provider | Not included |
| Weighted reciprocal rank fusion | Included |
| Multiple rankers in `RetrievalEngine` | Supported |
| Lifecycle ranking in retrieval | Supported |
| Built-in vector database/index | Not included |
| Built-in ranker result cache | Not included |
| Learning-to-rank model | Not included |
| Automatic ranker weight tuning | Not included |

A custom ranker can integrate these capabilities externally without requiring the core package to depend on a particular model provider or vector database.

## 8. Relevant source files

The implementation described in this guide lives in:

- `src/memory_on_steroids/retrieval/base.py`
- `src/memory_on_steroids/retrieval/bm25.py`
- `src/memory_on_steroids/retrieval/embedding.py`
- `src/memory_on_steroids/retrieval/semantic.py`
- `src/memory_on_steroids/retrieval/fusion.py`
- `src/memory_on_steroids/retrieval/engine.py`

Related documentation:

- [Retrieval](../core/retrieval.md)
- [Ranking](../core/ranking.md)
- [Evaluation](../core/evaluation.md)
- [Memory lifecycle](../MEMORY_LIFECYCLE.md)
- [Custom storage backend](custom-storage-backend.md)
