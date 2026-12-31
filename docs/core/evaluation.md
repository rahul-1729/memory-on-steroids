# Retrieval Evaluation

Retrieval evaluation measures whether a retrieval configuration returns relevant memories and places them near the top of the result list.

Memory on Steroids includes evaluation data models, a `RetrievalEvaluator`, and four metric functions:

- Precision@K
- Recall@K
- Normalized Discounted Cumulative Gain at K (NDCG@K)
- Reciprocal Rank, aggregated by the evaluator as Mean Reciprocal Rank (MRR)

The evaluation module measures retrieval behavior. It does not automatically tune ranking weights, train a ranker, or change the retrieval configuration.

This document describes the implementation in version `0.1.0`.

## What evaluation measures

A retrieval system can return relevant memories but still perform poorly if those memories appear too far down the ranked list. Evaluation therefore needs to consider both relevance and position.

For each test query, an evaluation case provides the set of memory IDs considered relevant. The evaluator runs the query against a retrieval engine, obtains its ordered results, and compares the returned IDs with the relevance set.

The metrics answer different questions:

| Metric | Main question |
| --- | --- |
| Precision@K | What proportion of the first K results are relevant? |
| Recall@K | What proportion of all known relevant memories appear in the first K results? |
| NDCG@K | How effectively are relevant results placed near the top? |
| Reciprocal Rank | How high is the first relevant result? |
| MRR | On average, how high is the first relevant result across queries? |

The implementation uses binary relevance: a memory ID is either in the relevant-ID set or it is not. It does not support graded relevance labels.

## Evaluation models

### EvaluationCase

An `EvaluationCase` represents one query and the memory IDs expected to be relevant to that query.

```python
from memory_on_steroids.evaluation.models import EvaluationCase

case = EvaluationCase(
    query="Which programming language does the user prefer?",
    relevant_memory_ids={
        "memory-python-preference",
        "memory-language-profile",
    },
)
```

Fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `query` | `str` | Non-empty query text. |
| `relevant_memory_ids` | `set[str]` at construction | Non-empty set of relevant memory identifiers. The model converts it to a `frozenset`. |

Validation:

- `query` must be a string.
- `query` cannot be empty or whitespace-only.
- `relevant_memory_ids` must be a `set` when passed to the constructor.
- The set cannot be empty.
- Every memory ID must be a non-empty string.

The dataclass is frozen. During initialization, the supplied set is converted to a `frozenset`, preventing later mutation of the relevance collection through the original set.

**Important API detail:** although the field annotation is `frozenset[str]`, the current constructor validation requires a built-in `set` as input. Pass a set literal or `set(...)`, not a `frozenset`, when constructing an `EvaluationCase`.

Example:

```python
case = EvaluationCase(
    query="Find the user's project details",
    relevant_memory_ids=set(["project-1", "project-2"]),
)
```

### EvaluationDataset

An `EvaluationDataset` is a non-empty collection of evaluation cases.

```python
from memory_on_steroids.evaluation.models import EvaluationDataset

dataset = EvaluationDataset(
    cases=[
        EvaluationCase(
            query="Which programming language does the user prefer?",
            relevant_memory_ids={"memory-python-preference"},
        ),
        EvaluationCase(
            query="What database is used in the project?",
            relevant_memory_ids={"memory-database"},
        ),
    ]
)
```

The `cases` argument must be a non-empty list containing only `EvaluationCase` instances.

The dataclass is frozen and converts the supplied list to a tuple during initialization. This prevents the original list from being used to mutate the dataset after construction.

A dataset should represent the query distribution you want to evaluate. Include different query types, wording, difficulty levels, and relevant-memory counts where those differences matter to the application.

## RetrievalEvaluator

`RetrievalEvaluator` runs an evaluation dataset against a retrieval engine and averages the metrics across all cases.

```python
from memory_on_steroids.evaluation.evaluator import RetrievalEvaluator

evaluator = RetrievalEvaluator(
    retrieval_engine=retrieval_engine,
    dataset=dataset,
    k_values=[1, 3, 5, 10],
)

results = evaluator.evaluate()
```

### Constructor

```python
RetrievalEvaluator(
    retrieval_engine: RetrievalEngineProtocol,
    dataset: EvaluationDataset,
    k_values: list[int],
)
```

Arguments:

- `retrieval_engine`: an object with a callable `retrieve()` method.
- `dataset`: an `EvaluationDataset`.
- `k_values`: a non-empty list of unique positive integers.

The evaluator uses a structural `Protocol` for the retrieval engine. It does not require a particular concrete engine class, but the supplied object must provide a callable method compatible with:

```python
retrieve(
    query: str,
    limit: int | None = None,
) -> list[Memory]
```

Validation of `k_values`:

- It must be a list.
- It cannot be empty.
- Every value must be an integer greater than zero.
- Boolean values are rejected.
- Values must be unique.

The evaluator is a frozen dataclass and converts `k_values` to a tuple after validation.

### Evaluation procedure

For every evaluation case, `evaluate()` calls:

```python
retrieval_engine.retrieve(
    query=case.query,
    limit=None,
)
```

It then extracts the returned `Memory.id` values and calculates Precision@K, Recall@K, and NDCG@K for every configured K. It also calculates reciprocal rank for the query.

Finally, it averages each metric over the number of evaluation cases.

The evaluator does not pass memory-type, source, metadata, or creation-time filters. It evaluates the retrieval engine's behavior using only each case's query and `limit=None`.

The evaluator requests all results by passing `limit=None`. It does not request only the largest configured K, because the reciprocal-rank calculation scans the returned list until it finds the first relevant result.

### Return value

`evaluate()` returns a dictionary mapping metric names to average values:

```python
{
    "precision@1": 0.75,
    "recall@1": 0.30,
    "ndcg@1": 0.75,
    "precision@5": 0.60,
    "recall@5": 0.80,
    "ndcg@5": 0.82,
    "mrr": 0.88,
}
```

The values above are illustrative only. The actual dictionary contains one precision, recall, and NDCG entry for each configured K, plus one `mrr` entry.

The metric names are lowercase. For example, `k_values=[1, 5]` produces:

```text
precision@1
recall@1
ndcg@1
precision@5
recall@5
ndcg@5
mrr
```

## Metric definitions

The implementation uses binary relevance. Let:

- \(R\) be the set of relevant memory IDs for a query.
- \(L\) be the ordered list of retrieved memory IDs.
- \(L_K\) be the first \(K\) IDs in \(L\).
- \(|R|\) be the number of relevant IDs.

### Precision@K

Precision@K measures the proportion of the first K retrieved positions that contain relevant memories.

\[
\operatorname{Precision@K} =
\frac{\text{number of relevant IDs in }L_K}{K}
\]

Example:

- Relevant IDs: `{A, C, E}`
- Retrieved order: `[A, B, C, D, F]`
- K: `5`
- Relevant results in the first five: `A` and `C`

\[
\operatorname{Precision@5} = \frac{2}{5} = 0.4
\]

Implementation:

```python
from memory_on_steroids.evaluation.metrics import precision_at_k

score = precision_at_k(
    retrieved_ids=["A", "B", "C", "D", "F"],
    relevant_ids={"A", "C", "E"},
    k=5,
)
```

The denominator is always K, even when fewer than K results are returned. For example, if only two results are returned and both are relevant, Precision@5 is `2 / 5 = 0.4`, not `1.0`.

This convention treats missing result positions as unfilled rather than shrinking the denominator to the number of returned results.

### Recall@K

Recall@K measures the proportion of all known relevant memories that appear in the first K results.

\[
\operatorname{Recall@K} =
\frac{\text{number of relevant IDs in }L_K}{|R|}
\]

Example:

- Relevant IDs: `{A, C, E, G}`
- Retrieved order: `[A, B, C, D, F]`
- K: `5`
- Relevant results in the first five: `A` and `C`

\[
\operatorname{Recall@5} = \frac{2}{4} = 0.5
\]

Implementation:

```python
from memory_on_steroids.evaluation.metrics import recall_at_k

score = recall_at_k(
    retrieved_ids=["A", "B", "C", "D", "F"],
    relevant_ids={"A", "C", "E", "G"},
    k=5,
)
```

Recall@K is useful when missing relevant memories is costly. It answers how much of the known relevant set the retrieval system has found by position K.

### NDCG@K

Normalized Discounted Cumulative Gain at K evaluates the placement of relevant results, giving more credit to relevant memories that appear earlier.

The implementation uses binary relevance:

\[
rel_i =
\begin{cases}
1 & \text{if the item at rank }i\text{ is relevant}\\
0 & \text{otherwise}
\end{cases}
\]

Discounted Cumulative Gain is:

\[
DCG@K =
\sum_{i=1}^{K}
\frac{rel_i}{\log_2(i+1)}
\]

Ideal DCG is the score obtained by placing as many relevant results as possible at the top:

\[
IDCG@K =
\sum_{i=1}^{\min(|R|,K)}
\frac{1}{\log_2(i+1)}
\]

Normalized DCG is:

\[
NDCG@K =
\frac{DCG@K}{IDCG@K}
\]

The score is between `0.0` and `1.0` for ordinary valid inputs. A score of `1.0` means the relevant results are ordered ideally within the first K positions.

Implementation:

```python
from memory_on_steroids.evaluation.metrics import ndcg_at_k

score = ndcg_at_k(
    retrieved_ids=["A", "B", "C", "D", "F"],
    relevant_ids={"A", "C", "E"},
    k=5,
)
```

The current implementation uses binary relevance. It does not accept graded relevance levels such as highly relevant, partially relevant, or irrelevant.

### Reciprocal Rank

Reciprocal Rank measures the position of the first relevant result for one query.

\[
RR =
\begin{cases}
\frac{1}{r} & \text{if the first relevant result is at rank }r\\
0 & \text{if no relevant result is retrieved}
\end{cases}
\]

Example:

```text
Retrieved order: [B, C, A, D]
Relevant IDs:    {A, C}
First relevant:  C at rank 2
Reciprocal Rank: 1 / 2 = 0.5
```

Implementation:

```python
from memory_on_steroids.evaluation.metrics import reciprocal_rank

score = reciprocal_rank(
    retrieved_ids=["B", "C", "A", "D"],
    relevant_ids={"A", "C"},
)
```

The function scans the complete retrieved list and returns as soon as it finds the first relevant ID. If no relevant ID is present, it returns `0.0`.

### Mean Reciprocal Rank

Mean Reciprocal Rank is the average of Reciprocal Rank over all evaluation cases.

\[
MRR =
\frac{1}{Q}
\sum_{q=1}^{Q} RR_q
\]

where \(Q\) is the number of evaluation queries.

`RetrievalEvaluator.evaluate()` calculates reciprocal rank for every case and returns the average under the key `"mrr"`.

MRR is especially useful when the application wants at least one relevant memory to appear near the top. It does not measure how many relevant memories appear after the first relevant result.

## Using the metric functions directly

The metric functions can be used independently of `RetrievalEvaluator`.

```python
from memory_on_steroids.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

retrieved = ["memory-a", "memory-b", "memory-c", "memory-d"]
relevant = {"memory-b", "memory-d", "memory-e"}

print("Precision@3:", precision_at_k(retrieved, relevant, 3))
print("Recall@3:", recall_at_k(retrieved, relevant, 3))
print("NDCG@3:", ndcg_at_k(retrieved, relevant, 3))
print("RR:", reciprocal_rank(retrieved, relevant))
```

The metric functions validate K for the K-based metrics:

- A boolean or non-integer K raises `TypeError`.
- K less than or equal to zero raises `ValueError`.

The functions expect the caller to supply retrieved IDs and relevant IDs in the appropriate collection types. The metric functions do not validate duplicate retrieved IDs or verify that IDs exist in a particular store.

## Building an evaluation dataset

A useful evaluation dataset starts with real application queries and human-checked relevance judgments.

Example:

```python
from memory_on_steroids.evaluation.models import (
    EvaluationCase,
    EvaluationDataset,
)

dataset = EvaluationDataset(
    cases=[
        EvaluationCase(
            query="Which language does the user prefer?",
            relevant_memory_ids={
                "memory-language-preference",
            },
        ),
        EvaluationCase(
            query="What is the user's current project?",
            relevant_memory_ids={
                "memory-project-description",
                "memory-project-goal",
            },
        ),
        EvaluationCase(
            query="Which database is used?",
            relevant_memory_ids={
                "memory-database-choice",
            },
        ),
    ]
)
```

The IDs must correspond to the memory records returned by the retrieval engine. If the evaluator retrieves a relevant memory but the ID is missing from the relevance set, that result will be counted as non-relevant.

### Dataset quality

Evaluation metrics are only as meaningful as the relevance judgments behind them.

A practical dataset should:

- Include queries that reflect actual application usage.
- Include different phrasings of similar information needs.
- Include both simple and ambiguous queries.
- Include cases with one relevant memory and cases with several relevant memories.
- Identify all known relevant memories for each query, not just the first one found.
- Avoid using the same query wording exclusively for one ranking configuration.
- Be reviewed when memory content, schemas, or application behavior changes.

The dataset model requires at least one relevant memory ID for every case. It cannot represent a query for which no memory is relevant. If no-answer behavior matters, evaluate that separately in application-level tests.

## Comparing retrieval configurations

The evaluator accepts any object with a compatible `retrieve()` method. This makes it possible to evaluate multiple retrieval engines against the same dataset.

For example:

```python
from memory_on_steroids.evaluation.evaluator import RetrievalEvaluator
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.semantic import SemanticRanker
from memory_on_steroids.retrieval.fusion import RankFusion

bm25_engine = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)

semantic_engine = RetrievalEngine(
    store=store,
    ranker=SemanticRanker(
        embedding_provider=embedding_provider,
    ),
)

hybrid_engine = RetrievalEngine(
    store=store,
    rankers=[
        BM25Ranker(),
        SemanticRanker(
            embedding_provider=embedding_provider,
        ),
    ],
    rank_fusion=RankFusion(k=60),
    ranking_weights=[1.0, 1.0],
)

k_values = [1, 3, 5, 10]

bm25_metrics = RetrievalEvaluator(
    retrieval_engine=bm25_engine,
    dataset=dataset,
    k_values=k_values,
).evaluate()

semantic_metrics = RetrievalEvaluator(
    retrieval_engine=semantic_engine,
    dataset=dataset,
    k_values=k_values,
).evaluate()

hybrid_metrics = RetrievalEvaluator(
    retrieval_engine=hybrid_engine,
    dataset=dataset,
    k_values=k_values,
).evaluate()
```

The three configurations can then be compared using the returned dictionaries.

The code is a configuration pattern. It assumes `store`, `dataset`, and `embedding_provider` have already been created and populated with the evaluation records.

### Comparing results

A simple comparison table can be assembled from the dictionaries:

| Metric | BM25 | Semantic | Hybrid |
| --- | ---: | ---: | ---: |
| Precision@1 | result | result | result |
| Recall@5 | result | result | result |
| NDCG@5 | result | result | result |
| MRR | result | result | result |

Replace the placeholders with actual metric values. Do not assume that one configuration is better solely because it wins on one metric.

Interpret the results in the context of the application:

- Higher Precision@K means a larger share of the top K results is relevant.
- Higher Recall@K means more of the known relevant memories are found within K positions.
- Higher NDCG@K means relevant results are generally placed closer to the top.
- Higher MRR means the first relevant result tends to appear earlier.

If users usually inspect only the first few results, metrics at small K values deserve particular attention.

## A repeatable evaluation workflow

A disciplined comparison process helps prevent overfitting to a few examples.

### 1. Establish a baseline

Evaluate the simplest retrieval configuration first. For example, use the store's unranked result order or a single BM25 ranker.

Record the complete metric dictionary.

### 2. Add one ranking signal at a time

Evaluate BM25 and semantic ranking separately. This identifies what each signal contributes before combining them.

### 3. Evaluate fusion

Combine ranking sources using RRF. Start with equal weights as a baseline.

### 4. Tune weights on a development set

Change one or more weights and compare the results. Keep a separate held-out dataset for final evaluation so that weight selection does not overfit the same cases used to report final performance.

### 5. Inspect individual failures

Aggregate metrics can hide important patterns. Inspect queries where:

- No relevant result appears.
- The first relevant result appears too low.
- Precision is low because many irrelevant memories rank highly.
- Recall is low because relevant memories are missing from the candidate set.
- One ranking method performs substantially better or worse than another.

### 6. Re-evaluate after material changes

Run the evaluation again when changing:

- Memory representation or content normalization.
- Storage filters or candidate selection.
- BM25 tokenization or parameters.
- Embedding model or provider.
- Rank-fusion weights or RRF constant.
- Lifecycle ranking behavior.

## Interpreting metrics carefully

### Precision and recall can move in opposite directions

A system can increase recall by returning more relevant memories while also returning more irrelevant memories, reducing precision. The correct trade-off depends on how the application consumes retrieved context.

### NDCG is position-sensitive

Precision and recall at K count relevant results in the top K without distinguishing their exact positions within that cutoff. NDCG discounts relevant results lower in the list, making it useful when the order within the top K matters.

### MRR focuses on the first relevant result

A system can have a strong MRR while missing several other relevant memories. Use MRR alongside recall or NDCG when multiple memories are needed to answer a query.

### Candidate generation affects every ranking metric

If a relevant memory is not returned by the storage candidate-selection stage, no ranker can place it in the final result. Low recall can therefore be caused by candidate filtering or storage behavior, not only by the ranking algorithm.

### The evaluator averages queries equally

`RetrievalEvaluator` computes each metric for each case and divides the total by the number of cases. Each query contributes equally to the final average, regardless of how many relevant memories it has.

This is macro-averaging across evaluation cases. It is not a micro-average over all retrieved memory IDs.

## Current implementation limitations

In version `0.1.0`:

- Relevance is binary. Graded relevance labels are not supported.
- Every evaluation case must have at least one relevant memory ID.
- The evaluator uses only the query text and does not expose per-case filters.
- The evaluator calls `retrieve(limit=None)` for every case.
- It evaluates memory IDs, not the semantic correctness of generated answers.
- It does not automatically tune ranker parameters or fusion weights.
- It does not calculate confidence intervals or statistical significance.
- It does not provide a built-in dataset split or cross-validation workflow.
- The metric functions do not validate duplicate IDs in the retrieved list.
- The evaluator averages metrics equally across cases.

Evaluation should therefore be treated as one part of retrieval validation. It does not replace qualitative inspection, application-level answer evaluation, latency measurement, or production monitoring.

## Related documentation

- [Retrieval](retrieval.md): retrieval pipeline and `RetrievalEngine`.
- [Ranking](ranking.md): BM25, semantic ranking, and rank fusion.
- [Storage](storage.md): candidate retrieval and filtering behavior.
- [Observability](observability.md): monitoring retrieval operations.
- [Custom ranker guide](../guides/custom-ranker.md): implementing ranking extensions.
