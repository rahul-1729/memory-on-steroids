# Ranking

Ranking determines the order in which candidate memories are returned. In Memory on Steroids, ranking is separated from storage and retrieval orchestration: stores provide candidate records, rankers order candidates, and rank fusion combines independent ranking signals.

This document focuses on the ranking algorithms and their implementation. For the end-to-end retrieval pipeline and `RetrievalEngine` API, see [Retrieval](retrieval.md).

## Ranking model

A `MemoryRanker` receives a query string and a list of candidate `Memory` objects. It returns a list ordered from highest to lowest preference.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.base import MemoryRanker


class MemoryRanker(ABC):
    def rank(self, query: str, memories: list[Memory]) -> list[Memory]:
        ...
```

The interface returns an ordered list rather than a list of numeric scores. This allows rankers with different scoring systems to participate without requiring their raw scores to be directly comparable.

The current release includes two relevance rankers:

- `BM25Ranker`: lexical relevance based on query-term occurrence in memory content.
- `SemanticRanker`: semantic relevance based on cosine similarity between embeddings.

It also includes `RankFusion`, which combines multiple ordered lists using weighted Reciprocal Rank Fusion (RRF).

## BM25 ranking

BM25 is a lexical ranking function. It estimates relevance using query-term frequency, term rarity across the candidate documents, and document-length normalization.

### Configuration

```python
from memory_on_steroids.retrieval.bm25 import BM25Ranker

ranker = BM25Ranker(k1=1.5, b=0.75)
```

- `k1` controls how quickly the contribution of repeated occurrences of a term saturates. It must be a finite positive number. Default: `1.5`.
- `b` controls document-length normalization. It must be finite and within `[0, 1]`. Default: `0.75`.

Boolean values are rejected for both parameters. Invalid types raise `TypeError`; invalid numeric values raise `ValueError`.

### Tokenization

The implementation lowercases the input and extracts tokens with:

```python
re.findall(r"\w+", text.lower())
```

This is a deliberately simple tokenizer. Punctuation separates tokens, while letters, digits, and underscore are treated as word characters by Python's regular-expression engine.

There is no built-in stemming, lemmatization, stop-word removal, synonym expansion, language-specific segmentation, or configurable tokenizer.

### Candidate-document statistics

For a retrieval call, BM25 receives the candidate memories selected by the storage filters. It tokenizes each memory's `content` and computes:

- **Term frequency**, \(f(t,d)\): the number of occurrences of term \(t\) in document \(d\).
- **Document frequency**, \(n_t\): the number of candidate documents containing term \(t\) at least once.
- **Corpus size**, \(N\): the number of candidate documents.
- **Document length**, \(|d|\): the number of tokens in a candidate document.
- **Average document length**, \(\operatorname{avgdl}\): the mean token count across candidate documents.

Document frequency counts a term once per document, regardless of how many times it appears in that document.

### Inverse document frequency

The implementation uses the BM25 inverse document frequency expression:

\[
\operatorname{IDF}(t) =
\ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)
\]

A term appearing in fewer candidate documents receives a higher IDF value. A term appearing in every candidate document receives a lower value.

### Term contribution

For a term \(t\) in document \(d\), the implementation calculates:

\[
\operatorname{score}(t,d) =
\operatorname{IDF}(t)
\cdot
\frac{f(t,d)(k_1+1)}
{f(t,d) + k_1\left(1-b+b\frac{|d|}{\operatorname{avgdl}}\right)}
\]

The memory's total BM25 score is the sum of the term contributions for the distinct terms in the query.

The ranker sorts memories by descending score. It returns the memories, not the numeric scores.

### Edge cases and behavior

- An empty candidate list returns `[]`.
- An empty or whitespace-only query raises `ValueError`.
- A non-string query raises `TypeError`.
- If every candidate memory tokenizes to zero tokens, average document length is zero and the original candidate order is returned.
- If a query term does not occur in any candidate document, its IDF lookup contributes `0.0`.
- If none of the query terms match any candidate, all scores are zero. Python's stable sort preserves the incoming candidate order for these ties.
- Candidate-set statistics are recalculated on each call.

**Candidate-set scope is important.** This implementation does not maintain a global corpus index. The IDF and average document length are calculated from the candidates supplied to `rank()`. Changing the storage filters can therefore change BM25 scores and ordering, even for memories whose content has not changed.

### When BM25 is useful

BM25 is a practical choice when users are likely to reuse the same vocabulary as the stored memories, especially for:

- Names, identifiers, product terms, and technical vocabulary.
- Exact or near-exact keyword matching.
- Queries where explainable lexical matching is valuable.
- A lightweight ranking signal that does not require an embedding service.

Its limitations are equally important. Lexical matching may fail when a query and a relevant memory use different wording, synonyms, paraphrases, or language variants.

## Semantic ranking

`SemanticRanker` ranks memories by cosine similarity between a query embedding and each memory-content embedding.

### Embedding provider contract

The library defines an abstract `EmbeddingProvider`. Applications supply the implementation:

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

The contract is:

- `embed()` returns one vector for one text.
- `embed_many()` returns one vector for each input text.
- The returned vectors must preserve the order of the input texts.
- Query and memory vectors must inhabit the same embedding space and have matching dimensions.

The library does not bundle a concrete embedding provider. It does not select a model, make network requests, or manage model credentials.

### Configuration

```python
from memory_on_steroids.retrieval.semantic import SemanticRanker

semantic_ranker = SemanticRanker(
    embedding_provider=embedding_provider,
)
```

The constructor requires an instance of `EmbeddingProvider`.

### Ranking procedure

For a non-empty query and non-empty candidate list, the implementation:

1. Calls `embedding_provider.embed(query)`.
2. Extracts the `content` field from each candidate memory.
3. Calls `embedding_provider.embed_many(contents)`.
4. Verifies that the number of returned memory vectors equals the number of candidates.
5. Computes cosine similarity between the query vector and each memory vector.
6. Sorts candidates by descending similarity.

The cosine similarity is:

\[
\operatorname{cosine}(q,m) =
\frac{q \cdot m}{\|q\|\|m\|}
\]

where \(q\) is the query vector and \(m\) is a memory vector.

### Validation and edge cases

The implementation checks:

- The query is a non-empty string after whitespace trimming.
- `memories` is a list containing only `Memory` instances.
- The number of vectors returned by `embed_many()` equals the number of candidate memories.
- Query and memory vector dimensions match.
- Vectors are not empty.
- Vector values are finite.
- If either vector has zero norm, similarity is `0.0`.

An empty candidate list returns `[]` before calling the provider.

The implementation does not cache vectors. It also does not validate every possible provider failure or normalize provider-specific output formats. A provider should return ordinary finite numeric vectors and should raise clear exceptions when it cannot generate an embedding.

### Operational considerations

Semantic ranking depends on the quality and suitability of the embedding model. Model choice, language coverage, domain adaptation, vector dimension, latency, and cost all affect the application.

Because the current ranker embeds candidate content during each call, repeated retrievals can incur repeated embedding work. Applications can reduce that cost with a provider-side or application-side cache. Cache keys should account for the memory content and embedding model/version so stale vectors are not reused after content or model changes.

### When semantic ranking is useful

Semantic ranking can retrieve relevant memories when the query and memory use different words but express similar meaning. It is particularly useful for paraphrases and natural-language questions.

It may be less suitable when exact identifiers or rare technical tokens dominate relevance. A lexical ranker can complement it.

## Weighted Reciprocal Rank Fusion

BM25 and semantic similarity do not produce directly comparable raw scores. Their scales and meanings differ. Lifecycle scoring is another distinct signal. Adding these raw scores directly would require score calibration.

`RankFusion` avoids that requirement by combining rank positions.

### Configuration

```python
from memory_on_steroids.retrieval.fusion import RankFusion

fusion = RankFusion(k=60)
```

`k` must be a non-negative integer. Boolean values are rejected. The default is `60`.

### API

```python
combine(
    rankings: list[list[Memory]],
    weights: list[float] | None = None,
) -> list[Memory]
```

Each element of `rankings` is one ordered list of memories. If `weights` is omitted, each ranking receives a weight of `1.0`.

If supplied, `weights` must be a list with exactly one value per ranking. Each weight must be a finite, non-negative integer or float. Booleans are rejected.

### RRF formula

For a memory \(d\), weighted RRF is:

\[
\operatorname{RRF}(d) =
\sum_{r \in R(d)}
\frac{w_r}{k + \operatorname{rank}_r(d)}
\]

where:

- \(R(d)\) is the set of input rankings that contain \(d\).
- \(w_r\) is the weight assigned to ranking \(r\).
- \(\operatorname{rank}_r(d)\) is the one-based position of \(d\) in ranking \(r\).
- \(k\) is the RRF constant.

The first item in a ranking has rank `1`, not `0`.

### Worked example

Suppose two rankers return:

| Position | Lexical ranking | Semantic ranking |
| ---: | --- | --- |
| 1 | Memory A | Memory B |
| 2 | Memory B | Memory C |
| 3 | Memory C | Memory A |

With equal weights and `k=60`:

\[
\operatorname{RRF}(A) =
\frac{1}{61} + \frac{1}{63}
\]

\[
\operatorname{RRF}(B) =
\frac{1}{62} + \frac{1}{61}
\]

\[
\operatorname{RRF}(C) =
\frac{1}{63} + \frac{1}{62}
\]

Memory B has the highest fused score because it is ranked first by the semantic ranker and second by the lexical ranker. The resulting order is B, A, C.

The purpose of the example is to illustrate rank-position aggregation. The actual implementation stores scores internally and returns only the ordered memories.

### Missing candidates and duplicates

A memory does not need to appear in every ranking. If it appears in at least one ranking, it is included in the fused result. It receives a contribution only from rankings in which it appears.

Duplicate memory IDs within one ranking raise `ValueError`. The same memory ID across different rankings is expected and is how independent signals contribute to one fused score.

The implementation identifies memories by `memory.id`. If separate `Memory` objects with the same ID occur in different rankings, the object encountered later is the object retained for the returned entry. In normal use, rankers should return the candidate objects they received.

### Weights

Weights control the relative contribution of each ranking:

- A larger weight increases that ranking's influence.
- A weight of `1.0` gives the ranking its unscaled RRF contribution.
- A weight of `0.0` removes that ranking's contribution.
- Weights must be finite and non-negative.

Weights are not probabilities and do not need to sum to one.

If every weight is zero, all fused scores are zero. The implementation then returns memories in first-seen insertion order across the input ranking lists.

### Tie behavior

The implementation sorts by descending fused score. Python's stable sorting preserves insertion order for equal scores. Insertion order is established by the first occurrence of each memory ID while traversing the ranking lists in input order.

Tie order should not be interpreted as an additional relevance signal.

## Choosing weights

There is no universally correct weight configuration. Weight selection depends on:

- The quality of each ranker for the application's query distribution.
- Whether exact terms or semantic similarity are more important.
- Whether lifecycle priority should affect retrieval strongly or only break relevance ties.
- The cost and latency of each ranking source.
- The consequences of false positives and false negatives.

Start with equal weights as a baseline, then evaluate alternative configurations on a representative dataset.

For example, an application could give lexical relevance slightly more influence when users frequently search for exact identifiers:

```python
ranking_weights = [1.25, 1.0]
```

If the engine uses two relevance rankers and a lifecycle engine, it needs three weights, in this order:

1. First configured relevance ranker.
2. Second configured relevance ranker.
3. Lifecycle ranking.

The engine validates that the weight count matches the configured ranking sources. Weight values are passed to `RankFusion`.

Do not tune weights solely by inspecting a few hand-picked queries. Use a held-out evaluation set where possible.

## Ranking with lifecycle priority

The retrieval engine can include lifecycle ordering as an additional ranking source. It asks the configured `LifecycleEngine` to score candidate memories, sorts candidates by descending lifecycle score, and passes that ordered list to RRF alongside relevance rankings.

This is rank-level fusion. The engine does not add lifecycle scores directly to BM25 scores or cosine similarities.

A configuration with BM25, semantic ranking, and lifecycle ranking can look like this:

```python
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
```

The weights correspond to the two relevance rankers followed by the lifecycle ranking.

The lifecycle engine may require `agent_id`, depending on its configured strategy. The retrieval call also accepts `now` so lifecycle scoring can be evaluated at a controlled, timezone-aware timestamp.

See [Memory lifecycle](../concepts/memory-lifecycle.md) and [Adaptive learning](adaptive-learning.md) for lifecycle scoring details.

## Building a custom ranker

A custom ranker implements the `MemoryRanker` interface:

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.base import MemoryRanker


class ImportanceRanker(MemoryRanker):
    def rank(self, query: str, memories: list[Memory]) -> list[Memory]:
        return sorted(
            memories,
            key=lambda memory: memory.importance,
            reverse=True,
        )
```

The example ranks by the `importance` field and does not use the query. It is useful for demonstrating the interface, but should not be mistaken for a semantic or lexical relevance ranker.

A robust custom ranker should:

- Return only `Memory` instances.
- Define behavior for an empty candidate list.
- Preserve candidate identity and avoid modifying stored records.
- Return a deterministic order where practical.
- Document whether it returns every candidate or intentionally selects a subset.
- Handle provider failures and malformed external data deliberately.
- Avoid depending on a particular store's insertion order unless that dependency is intentional.

The engine does not expose a numeric score protocol for custom rankers. A custom ranker communicates preference through ordering.

## Evaluation and tuning

Ranking quality should be measured against query-relevant ground truth, not just runtime behavior.

The package includes retrieval evaluation utilities and metrics such as:

- Precision at \(k\).
- Recall at \(k\).
- Normalized Discounted Cumulative Gain (NDCG) at \(k\).
- Reciprocal Rank, aggregated as Mean Reciprocal Rank (MRR).

A useful tuning process is:

1. Build a representative dataset of queries and relevant memory IDs.
2. Establish a baseline using one ranking source.
3. Evaluate lexical ranking.
4. Evaluate semantic ranking.
5. Evaluate combined rankings with equal weights.
6. Vary weights and the RRF `k` parameter.
7. Compare results on held-out queries.
8. Re-evaluate after changing the embedding model, tokenizer, memory representation, or candidate filters.

The RRF constant `k` changes how strongly rank position affects the contribution. It should be tuned empirically rather than treated as a universal constant.

See [Evaluation](../guides/evaluation.md) for the evaluation workflow and metric definitions.

## Current limitations

The ranking implementation in version `0.1.0` has these boundaries:

- BM25 uses simple regular-expression tokenization and candidate-set statistics.
- There is no stemming, lemmatization, stop-word configuration, synonym expansion, or language-specific analyzer.
- There is no persistent BM25 index.
- Semantic ranking requires an application-provided embedding provider.
- Semantic ranking does not cache embeddings.
- There is no cross-encoder or learned reranker included.
- Rankers return ordered memories rather than scores, so the engine cannot expose per-ranker score explanations through the current interface.
- RRF combines ranks, not raw scores.
- There is no automatic weight-learning mechanism for ranking weights in the retrieval engine.

These are current implementation limits, not restrictions on what applications may build around the interfaces.

## Related documentation

- [Retrieval](retrieval.md): retrieval orchestration, filtering, and pagination.
- [Storage](storage.md): candidate selection and storage contracts.
- [Memory lifecycle](../concepts/memory-lifecycle.md): lifecycle ranking signal.
- [Adaptive learning](adaptive-learning.md): adaptive lifecycle scoring.
- [Evaluation guide](../guides/evaluation.md): measuring retrieval quality.
- [Custom ranker guide](../guides/custom-ranker.md): implementing a ranker.
