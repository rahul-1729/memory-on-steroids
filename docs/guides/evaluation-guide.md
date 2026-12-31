# Evaluating Memory Retrieval

A memory system should be evaluated against the tasks it is expected to support. A retrieval result can look reasonable while still omitting important memories, ranking useful memories too low, or returning irrelevant records.

Memory on Steroids includes an evaluation module for measuring retrieval quality against a labelled dataset. This guide explains how to build that dataset, run the evaluator, compare ranking configurations, and interpret the metrics.

The evaluation module measures retrieval results. It does not automatically decide which memories are relevant, generate labels, evaluate the factual quality of an LLM response, or measure the overall success of an agent.

## 1. What should be evaluated?

Start by defining the retrieval task. Different memory use cases require different relevance criteria.

Examples:

| Agent task | Example query | What counts as relevant |
|---|---|---|
| Preference recall | “How should I format the report?” | Memories containing the user's relevant formatting preferences |
| Project continuity | “What did we decide about the database?” | Memories recording the applicable project decision |
| Episodic recall | “What happened in the previous planning session?” | Memories describing that event |
| Procedural recall | “What validation steps should I run?” | Memories containing the relevant procedure |
| Technical assistance | “How did we configure the deployment?” | Memories with the applicable configuration details |

Do not label a memory relevant merely because it shares a topic with the query. Relevance should mean that the memory would help answer or complete the specific task.

A useful evaluation dataset should represent:

- Common queries from real or realistic agent workflows.
- Different memory types and content lengths.
- Exact-term queries and paraphrased queries.
- Queries with one relevant memory and queries with several.
- Ambiguous or overlapping memories.
- Cases where the correct memory is older or less frequently accessed.
- Queries where the candidate set contains plausible but irrelevant memories.

Use representative data, and remove or anonymize personal information before sharing evaluation fixtures.

## 2. Create labelled evaluation cases

The evaluation module uses two data structures:

- `EvaluationCase`: one query and the set of memory IDs considered relevant.
- `EvaluationDataset`: a non-empty collection of evaluation cases.

The current `EvaluationCase` constructor requires `relevant_memory_ids` to be a Python `set` of non-empty strings. It converts that set to a `frozenset` internally.

```python
from memory_on_steroids.evaluation.models import (
    EvaluationCase,
    EvaluationDataset,
)

cases = [
    EvaluationCase(
        query="What database does the project use?",
        relevant_memory_ids={
            "memory-database-choice",
            "memory-database-migration",
        },
    ),
    EvaluationCase(
        query="What format does the user prefer for reports?",
        relevant_memory_ids={
            "memory-report-preference",
        },
    ),
]

dataset = EvaluationDataset(cases=cases)
```

The IDs in this example are illustrative. They must match the IDs of actual memory records returned by the retrieval engine being evaluated.

### Why labels matter

The evaluator does not inspect memory content to decide relevance. It compares retrieved memory IDs with the IDs supplied in each `EvaluationCase`.

That means the quality of the labels directly affects the meaning of the metrics. If relevant memories are missing from the labels, a correct retrieval can be counted as irrelevant. If irrelevant memories are incorrectly labelled as relevant, the scores can be inflated.

### Build labels carefully

A practical labelling workflow:

1. Write a query that represents a real agent task.
2. Identify the memory records that contain information needed for that task.
3. Record their stable memory IDs.
4. Have a second reviewer check ambiguous cases where possible.
5. Keep the relevance definition consistent across the dataset.
6. Version the dataset when labels or memory contents change.

The current evaluation model supports binary relevance: each memory ID is either in the relevant set or not. It does not support graded relevance labels such as “highly relevant” and “partially relevant”.

## 3. Prepare the retrieval engine

The evaluator accepts an object with a callable `retrieve(query, limit=None)` method. The built-in `RetrievalEngine` satisfies this interface.

For a simple lexical baseline:

```python
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore

store = InMemoryStore()

# Add your evaluation memories to the store before evaluating.
# Each memory must have a stable ID matching the dataset labels.

retrieval_engine = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)
```

The retrieval engine should use the same corpus and relevant configuration that you intend to evaluate. If the dataset refers to memory IDs that are not present in the store, those IDs cannot be retrieved and the scores will reflect that.

For a reproducible experiment, record:

- The memory corpus or corpus version.
- The evaluation dataset version.
- The ranker implementation and configuration.
- The retrieval and lifecycle configuration.
- The package version.
- Any embedding model/provider version.
- The date and environment in which the experiment ran.

## 4. Run RetrievalEvaluator

Create a `RetrievalEvaluator` with the engine, dataset, and one or more positive integer values of `k`.

```python
from memory_on_steroids.evaluation.evaluator import RetrievalEvaluator

evaluator = RetrievalEvaluator(
    retrieval_engine=retrieval_engine,
    dataset=dataset,
    k_values=[1, 3, 5, 10],
)

results = evaluator.evaluate()

for metric, score in results.items():
    print(f"{metric}: {score:.4f}")
```

The returned dictionary contains:

- `precision@k`
- `recall@k`
- `ndcg@k`
- `mrr`

for every requested value of `k`, except that MRR is reported once as `mrr`, not separately for each `k`.

The evaluator averages each metric across all cases in the dataset.

### Evaluator behaviour to understand

The current implementation:

1. Calls `retrieval_engine.retrieve(query=case.query, limit=None)` for each case.
2. Extracts the returned `Memory.id` values in their returned order.
3. Calculates Precision@K, Recall@K, and NDCG@K for every configured K.
4. Calculates reciprocal rank for the first relevant result.
5. Averages each metric over the number of evaluation cases.

The evaluator does not pass metadata filters, memory-type filters, or a per-case candidate set. If your experiment requires those, prepare an appropriate engine or wrapper whose `retrieve` method applies the intended evaluation scope.

`k_values` must be a non-empty list of unique positive integers. Boolean values are rejected even though `bool` is a subclass of `int` in Python.

## 5. Understand the metrics

The evaluation module implements four metrics. Three are calculated at each requested cutoff K; reciprocal rank is calculated over the full returned list.

### Precision@K

Precision@K measures the fraction of the first K retrieved positions that contain relevant memories:

\[
\operatorname{Precision@K} =
\frac{\text{relevant memories in the first K results}}{K}
\]

Example:

- Relevant IDs: `{A, C}`
- Retrieved IDs: `[A, B, C, D]`
- K: `3`
- Relevant results in the first three: `A` and `C`

\[
\operatorname{Precision@3} = \frac{2}{3} \approx 0.667
\]

Implementation detail: the package divides by K even if fewer than K memories are returned. For example, if only one memory is returned for K=5 and it is relevant, Precision@5 is `1/5`, not `1/1`.

Use precision when the number of irrelevant results shown to the agent matters, especially when only a small context window is available.

### Recall@K

Recall@K measures how many of the labelled relevant memories appear in the first K results:

\[
\operatorname{Recall@K} =
\frac{\text{relevant memories in the first K results}}
{\text{total labelled relevant memories}}
\]

Example:

- Relevant IDs: `{A, C, E}`
- Retrieved IDs: `[A, B, C, D]`
- K: `3`

Two of the three relevant memories appear in the first three results:

\[
\operatorname{Recall@3} = \frac{2}{3} \approx 0.667
\]

Use recall when missing relevant context is costly. For example, an agent may need to retrieve all applicable constraints before taking an action.

### NDCG@K

Normalized Discounted Cumulative Gain rewards relevant results near the top of the ranking more than relevant results lower down.

The implementation uses binary relevance:

\[
DCG@K =
\sum_{i=1}^{K}
\frac{rel_i}{\log_2(i+1)}
\]

where \(rel_i=1\) when the memory at rank \(i\) is relevant and \(0\) otherwise.

The ideal DCG places all relevant memories first:

\[
IDCG@K =
\sum_{i=1}^{\min(R,K)}
\frac{1}{\log_2(i+1)}
\]

where \(R\) is the number of labelled relevant memories.

Then:

\[
NDCG@K = \frac{DCG@K}{IDCG@K}
\]

NDCG@K is between 0 and 1 for valid binary-relevance inputs. A score closer to 1 means the ranking places relevant memories nearer the top.

Use NDCG when the order of relevant memories matters, not just whether they appear somewhere in the top K.

### Mean Reciprocal Rank (MRR)

Reciprocal rank measures the position of the first relevant result:

\[
RR = \frac{1}{\text{rank of the first relevant result}}
\]

If the first relevant memory is at rank 1, the reciprocal rank is 1. If it is at rank 4, the reciprocal rank is 0.25. If there is no relevant result, it is 0.

MRR is the average reciprocal rank across all evaluation cases:

\[
MRR = \frac{1}{N}\sum_{i=1}^{N} RR_i
\]

The package calculates MRR across the full list returned by the retrieval engine. It is not truncated to the largest K in `k_values`.

Use MRR when getting at least one useful memory near the top is especially important.

## 6. Compare ranking configurations

A useful evaluation compares a simple baseline with alternative ranking strategies using the same corpus and labels.

For example, compare:

1. BM25 lexical ranking.
2. Semantic ranking.
3. A hybrid of BM25 and semantic ranking using RRF.

### BM25 baseline

```python
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine

bm25_engine = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)

bm25_results = RetrievalEvaluator(
    retrieval_engine=bm25_engine,
    dataset=dataset,
    k_values=[1, 3, 5, 10],
).evaluate()
```

### Semantic ranking

The package includes `SemanticRanker`, but not a concrete embedding provider. Supply an implementation of `EmbeddingProvider` that uses the model and service you want to evaluate.

```python
from memory_on_steroids.retrieval.semantic import SemanticRanker

semantic_engine = RetrievalEngine(
    store=store,
    ranker=SemanticRanker(embedding_provider),
)

semantic_results = RetrievalEvaluator(
    retrieval_engine=semantic_engine,
    dataset=dataset,
    k_values=[1, 3, 5, 10],
).evaluate()
```

Use the same dataset and corpus for both runs. If the embedding provider or model changes, record that as a separate experiment configuration.

### Hybrid ranking with RRF

```python
from memory_on_steroids.retrieval.fusion import RankFusion

hybrid_engine = RetrievalEngine(
    store=store,
    rankers=[
        BM25Ranker(),
        SemanticRanker(embedding_provider),
    ],
    rank_fusion=RankFusion(k=60),
    ranking_weights=[1.0, 1.0],
)

hybrid_results = RetrievalEvaluator(
    retrieval_engine=hybrid_engine,
    dataset=dataset,
    k_values=[1, 3, 5, 10],
).evaluate()
```

RRF combines ranking positions rather than adding raw BM25 and cosine-similarity scores. This avoids assuming that those score scales are directly comparable.

The weights are passed in the same order as the rankers. Use the same dataset and retrieval corpus when comparing weights.

## 7. Tune ranking weights systematically

Do not choose weights based on a single query or a small number of hand-picked examples. Use a repeatable experiment.

For example, evaluate several candidate weight combinations:

```python
weight_candidates = [
    [1.0, 1.0],
    [1.0, 0.5],
    [0.5, 1.0],
    [1.0, 0.25],
]

experiments = {}

for weights in weight_candidates:
    engine = RetrievalEngine(
        store=store,
        rankers=[
            BM25Ranker(),
            SemanticRanker(embedding_provider),
        ],
        ranking_weights=weights,
    )

    evaluator = RetrievalEvaluator(
        retrieval_engine=engine,
        dataset=dataset,
        k_values=[3, 5, 10],
    )

    experiments[tuple(weights)] = evaluator.evaluate()
```

Compare the results against the metric that matches the application objective. For example:

- If the agent has a strict context budget, prioritize precision at the context cutoff.
- If missing any relevant constraint is dangerous, pay close attention to recall.
- If the first retrieved memory strongly influences the response, inspect NDCG and MRR.
- If several metrics matter, define a selection rule before looking at the results.

The package does not provide automatic hyperparameter optimization or statistical significance testing. The loop above is a simple experiment runner.

### Avoid overfitting

Do not repeatedly tune weights against the same small dataset and then report that dataset's score as evidence of general performance.

Where possible, split labelled queries into:

- A development set for choosing rankers and weights.
- A held-out test set for estimating performance after configuration is selected.

Keep related or near-duplicate queries in the same split to reduce leakage.

## 8. Evaluate lifecycle ranking separately and in combination

Lifecycle ranking and query relevance represent different signals:

- Relevance ranking estimates how well a memory matches the current query.
- Lifecycle ranking estimates a memory's lifecycle value under the configured policy.

You can evaluate a retrieval engine with lifecycle ranking enabled:

```python
lifecycle_engine = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
    lifecycle_engine=lifecycle,
    ranking_weights=[1.0, 0.5],
)

lifecycle_results = RetrievalEvaluator(
    retrieval_engine=lifecycle_engine,
    dataset=dataset,
    k_values=[3, 5, 10],
).evaluate()
```

Compare this with the same engine without lifecycle ranking. Keep the corpus, labels, query set, and all other settings fixed.

A lifecycle strategy may intentionally prioritize durable or important memories, but that does not guarantee better query relevance. Measure the effect rather than assuming lifecycle scoring improves every retrieval task.

If adaptive lifecycle scoring is used, ensure the retrieval calls supply the required `agent_id`. The evaluator's current protocol only calls `retrieve(query, limit=None)`, so it does not directly provide an `agent_id` argument. To evaluate an agent-specific adaptive configuration, wrap the engine with an object that supplies the required fixed scope:

```python
class ScopedRetrieval:
    def __init__(self, engine, agent_id: str):
        self.engine = engine
        self.agent_id = agent_id

    def retrieve(self, query: str, limit: int | None = None):
        return self.engine.retrieve(
            query=query,
            limit=limit,
            agent_id=self.agent_id,
        )
```

Then pass the wrapper to `RetrievalEvaluator`. This wrapper is an application-level adapter, not a built-in package class.

## 9. Build a repeatable benchmark

A benchmark should be reproducible and useful for detecting regressions.

A practical benchmark record can include:

| Field | Example |
|---|---|
| Dataset version | `retrieval-v1.2` |
| Corpus version | `memories-2026-12-15` |
| Package version | `0.1.0` |
| Ranker | BM25 + semantic |
| Fusion | RRF |
| Weights | `[1.0, 0.5]` |
| K values | `[3, 5, 10]` |
| Embedding model | Exact provider/model identifier |
| Environment | Python version and relevant hardware |
| Results | Full evaluator output |

Store benchmark results outside the package's core memory corpus. This makes it easier to compare runs without changing the memory records being evaluated.

### Keep a baseline

After establishing a trusted baseline, save its metric results and configuration. Run the same benchmark after changes to:

- Tokenization or lexical ranking.
- Embedding model or provider.
- RRF weights.
- Lifecycle strategy or configuration.
- Candidate filtering.
- Memory creation and update policies.
- Retrieval-engine implementation.

A regression threshold should reflect the task. A small change in aggregate NDCG may matter greatly if it affects a critical query category.

### Segment results

Aggregate metrics can hide important failures. Consider maintaining separate evaluation datasets or reports for:

- Memory type.
- Query category.
- Exact-match versus paraphrased queries.
- Short versus long queries.
- Recent versus older memories.
- Single-answer versus multi-memory queries.

The built-in `RetrievalEvaluator` returns aggregate metrics for the supplied dataset. It does not automatically group or segment results. For segmented reporting, run it against separate datasets or implement an application-level reporting layer.

## 10. Common evaluation mistakes

### Labelling only the memory you expect the ranker to return

If several memories are genuinely useful, include all of them in the relevant set. Otherwise, a valid result can be penalized.

### Treating topical similarity as relevance

A memory about the same subject is not necessarily useful for the query. Define relevance in terms of the task the memory should support.

### Comparing runs with different corpora

A ranker can appear better simply because its candidate corpus changed. Keep the corpus fixed when comparing rankers or weights.

### Using only one metric

Precision, recall, NDCG, and MRR measure different properties. Select metrics based on the application objective and inspect more than one where appropriate.

### Evaluating only easy queries

Include paraphrases, ambiguous queries, old memories, and cases with multiple relevant records. A benchmark made only of exact keyword matches will overstate lexical retrieval quality.

### Ignoring missing labels

The current dataset requires at least one relevant memory ID per case. It cannot represent a query for which no memory is relevant. If no-answer behaviour is important, test it separately at the application level or extend the evaluation design.

### Assuming MRR is limited by K

The built-in evaluator calculates MRR over the full retrieved list. It does not calculate `mrr@k`.

### Assuming NDCG supports graded relevance

The current implementation uses binary relevance. It cannot distinguish a highly relevant memory from a partially relevant one.

### Treating retrieval scores as agent quality

High retrieval metrics do not prove that the model used the memories correctly, produced a factual answer, or completed the task successfully. Evaluate downstream response quality and task outcomes separately.

## 11. What the current evaluation module does not measure

| Evaluation capability | Current status |
|---|---|
| Precision@K | Included |
| Recall@K | Included |
| NDCG@K with binary relevance | Included |
| Mean Reciprocal Rank | Included |
| Average metrics across evaluation cases | Included |
| Dataset and case validation | Included |
| Graded relevance | Not included |
| Queries with zero relevant memories | Not supported by `EvaluationCase` |
| Per-category metric breakdown | Not included |
| Confidence intervals or significance tests | Not included |
| Latency and throughput benchmarks | Not included |
| Memory extraction quality | Not included |
| LLM answer correctness or faithfulness | Not included |
| Automatic weight tuning | Not included |
| Built-in benchmark persistence/reporting | Not included |

These boundaries are important when interpreting evaluation results. The evaluator is a retrieval-ranking evaluation utility, not a complete agent evaluation framework.

## 12. Source files and tests

The evaluation implementation is located in:

- `src/memory_on_steroids/evaluation/models.py`
- `src/memory_on_steroids/evaluation/evaluator.py`
- `src/memory_on_steroids/evaluation/metrics.py`

Relevant tests are located in:

- `tests/evaluation/test_evaluator.py`
- `tests/evaluation/test_metrics.py`

Run the focused tests from the project root:

```powershell
uv run pytest tests/evaluation -q
```

Run the full test suite before committing a documentation or implementation change:

```powershell
uv run pytest
```

Run Ruff as an additional quality check:

```powershell
uv run ruff check .
```

Related documentation:

- [Retrieval](../core/retrieval.md)
- [Ranking](../core/ranking.md)
- [Adaptive learning](../core/adaptive-learning.md)
- [Memory lifecycle](../MEMORY_LIFECYCLE.md)
- [Custom ranker](custom-ranker.md)
- [Agent integration](agent-integration.md)
