# Memory Lifecycle

This document describes the lifecycle-scoring behaviour implemented by Memory on Steroids `0.1.0`, the policies applied by `LifecycleEngine`, and the broader lifecycle principles that guide future development.

It deliberately distinguishes **implemented behaviour** from **design guidance**. A lifecycle score is not a deletion command, and the package does not currently implement automatic expiration, archival, or forgetting.

## 1. What lifecycle management means in this package

A memory record can be created, retrieved, accessed, updated, consolidated into another record, and eventually become less useful to an application. Lifecycle scoring provides one signal for deciding how much priority a memory should receive.

In the current release, lifecycle management is deliberately narrow:

- Calculate a normalized lifecycle score for one memory or a batch of memories.
- Support exponential, hybrid, and adaptive scoring strategies.
- Allow a per-memory `decay_rate` to override the configured default.
- Treat semantic and procedural memories as persistent by default unless they explicitly opt into decay.
- Optionally emit lifecycle scoring events.

The engine does **not** delete, archive, expire, invalidate, or rewrite memory records. Applications decide how to use the returned scores.

## 2. Lifecycle concepts that must remain distinct

| Operation | Meaning | Implemented by the lifecycle engine? |
|---|---|---|
| Scoring / decay | Calculate a changing priority or retention score | Yes |
| Expiration | Stop retaining a record after a condition or time | No |
| Archival | Move a record out of an active set while retaining it | No |
| Invalidation | Mark information as no longer valid | No |
| Supersession | Indicate that a newer record replaces an earlier claim | No |
| Deletion | Remove a record from storage | No; storage exposes deletion separately |
| Unlearning | Remove or correct an incorrect memory and its downstream influence | No |

A low lifecycle score does not mean a memory has been deleted or is factually incorrect. It is only a score.

## 3. Memory-type policy

`LifecycleEngine` defines semantic and procedural memories as persistent types. If a memory is `SEMANTIC` or `PROCEDURAL` and its `decay_rate` is `None`, the engine returns `1.0` without applying the configured decay strategy.

| Memory type | Default lifecycle behaviour |
|---|---|
| `WORKING` | Eligible for configured lifecycle scoring |
| `EPISODIC` | Eligible for configured lifecycle scoring |
| `SEMANTIC` | Score is `1.0` by default |
| `PROCEDURAL` | Score is `1.0` by default |

This policy is not an assertion that semantic or procedural knowledge can never become outdated. It means elapsed time alone does not lower their score by default. An application can explicitly set `decay_rate` on an individual semantic or procedural memory to opt it into scoring.

The persistent-memory shortcut applies in both `score()` and `score_many()`, including when the adaptive strategy is selected.

## 4. Configuration

`MemoryConfig` is a frozen dataclass in `memory_on_steroids.config`.

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.types import DecayStrategy

config = MemoryConfig(
    decay_strategy=DecayStrategy.HYBRID,
    default_decay_rate=0.1,
    enable_decay=True,
)
```

| Field | Default | Description |
|---|---:|---|
| `decay_strategy` | `DecayStrategy.HYBRID` | Strategy selected by the lifecycle engine |
| `default_decay_rate` | `0.1` | Rate used when a memory has no explicit rate |
| `enable_decay` | `True` | Global switch for lifecycle scoring |

`decay_strategy` must be a `DecayStrategy` enum member. `default_decay_rate` must be a finite, non-negative number; booleans are rejected even though Python treats `bool` as a numeric subtype. `enable_decay` must be a boolean.

Available values:

```python
DecayStrategy.EXPONENTIAL
DecayStrategy.HYBRID
DecayStrategy.ADAPTIVE
```

When `enable_decay=False`, `score()` returns `1.0` and `score_many()` returns `1.0` for every supplied memory. The engine does not need to select or execute a strategy in this case.

### Per-memory override

`Memory.decay_rate` can override `MemoryConfig.default_decay_rate`:

```python
memory = Memory(
    content="A temporary task observation",
    memory_type=MemoryType.EPISODIC,
    decay_rate=0.25,
)
```

A value of `0.0` is valid and disables time-based decay within the exponential and hybrid formulas. `None` means use the configured default, except for semantic and procedural memories, where `None` activates the persistent-memory policy.

## 5. LifecycleEngine API

```python
from datetime import UTC, datetime

from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine

engine = LifecycleEngine(config=MemoryConfig())
now = datetime.now(UTC)
score = engine.score(memory, now=now)
scores = engine.score_many([memory], now=now)
```

Constructor:

```python
LifecycleEngine(
    config: MemoryConfig,
    adaptive_strategy: AdaptiveStrategy | None = None,
    event_emitter: EventEmitter | None = None,
)
```

Single-memory scoring:

```python
score(
    memory: Memory,
    *,
    now: datetime,
    agent_id: str | None = None,
) -> float
```

Batch scoring:

```python
score_many(
    memories: list[Memory],
    *,
    now: datetime,
    agent_id: str | None = None,
) -> dict[str, float]
```

Scores are keyed by `memory.id` in batch mode. The engine expects `now` to be timezone-aware. It also rejects a `now` value earlier than the relevant memory timestamps when a scoring strategy evaluates that memory.

### Agent identifiers

An `agent_id` is required when the selected strategy is adaptive and there are eligible memories to score. The identifier scopes the adaptive model loaded from the adaptive state store. It must be a non-empty string.

Persistent semantic and procedural memories that do not opt into decay are assigned `1.0` before adaptive scoring. Consequently, a batch containing only such memories does not need an `agent_id`.

## 6. Exponential strategy

The exponential strategy uses the time since the memory's most recent access, or its creation time if it has never been accessed.

Let:

- \(\lambda\) be the decay rate, measured per day.
- \(t\) be elapsed time in days since the reference timestamp.
- The reference timestamp be `last_accessed_at` when present, otherwise `created_at`.

The score is:

\[
S_{exp}(t) = e^{-\lambda t}
\]

Properties:

- At zero elapsed time, the score is `1.0`.
- As elapsed time increases, the score decreases monotonically when the rate is positive.
- A rate of `0.0` produces a score of `1.0`.
- Accessing a memory updates `last_accessed_at` through `Memory.record_access()`, which resets the reference point for subsequent scoring.

The strategy implementation is `memory_on_steroids.lifecycle.strategies.exponential.ExponentialStrategy`.

### Implementation caveat in 0.1.0

`ExponentialStrategy.score()` currently validates that `agent_id` is a non-empty string, even though the exponential formula does not use an agent identifier. `LifecycleEngine` does not pass an `agent_id` to non-adaptive strategies. Therefore, selecting `DecayStrategy.EXPONENTIAL` through `LifecycleEngine.score()` currently reaches this validation with `None` and raises `TypeError` for an eligible memory. The strategy can be called directly with a non-empty `agent_id`, but that is not a meaningful requirement of the exponential algorithm.

This is an implementation defect, not intended API behaviour. Do not build application logic around the requirement to supply an agent identifier to exponential scoring. The issue should be corrected in code and covered by an engine-level regression test before the exponential strategy is advertised as fully usable through `LifecycleEngine`.

## 7. Hybrid strategy

The hybrid strategy combines two temporal signals with bounded protection from importance and access frequency. It is the default strategy in `MemoryConfig`.

### 7.1 Temporal signals

The implementation calculates two exponential scores:

\[
C = e^{-\lambda (0.4) a_c}
\]

\[
A = e^{-\lambda (0.6) a_a}
\]

where:

- \(a_c\) is the age in days since creation.
- \(a_a\) is the age in days since last access, or creation if never accessed.
- \(\lambda\) is the effective decay rate.

It then combines them:

\[
T = 0.4C + 0.6A
\]

The last-access signal receives the larger temporal weight. A recent access can therefore preserve more lifecycle priority than creation recency alone.

### 7.2 Access-frequency normalization

Raw access counts are unbounded. The implementation normalizes them using a saturation constant of `5`:

\[
F = \frac{n}{n + 5}
\]

where \(n\) is `memory.access_count`. This value is `0` when there have been no accesses and approaches `1` as the count grows.

### 7.3 Retention protection

Importance and normalized access frequency are combined:

\[
P = 0.8(0.6I + 0.4F)
\]

where \(I\) is `memory.importance`. The maximum protection coefficient is `0.8`.

The final score is:

\[
S_{hybrid} = T + (1-T)P
\]

This formula adds a bounded protection component to the temporal score. Importance and access frequency do not replace the temporal score; they protect a portion of the score that would otherwise be lost through decay.

### 7.4 Interpretation

- A newer memory generally has a higher temporal score than an older one, all else equal.
- A recently accessed memory generally scores higher than an otherwise equivalent memory that has not been accessed recently.
- Higher importance increases retention protection.
- More accesses increase protection, with diminishing returns due to normalization.
- The final score remains in the normalized lifecycle-priority range `[0.0, 1.0]` for valid `Memory` inputs and non-negative finite rates.
- A decay rate of `0.0` produces a temporal score of `1.0`, and therefore a final score of `1.0`.

The strategy does not mutate or delete memories. Its implementation is `memory_on_steroids.lifecycle.strategies.hybrid.HybridStrategy`.

## 8. Adaptive strategy

The adaptive strategy uses an agent-specific `AdaptiveModel` to estimate lifecycle priority from normalized memory features. It is integrated into `LifecycleEngine` by injecting an `AdaptiveStrategy` instance.

```python
from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.types import DecayStrategy

state_store = InMemoryAdaptiveStateStore()
adaptive_strategy = AdaptiveStrategy(state_store)

engine = LifecycleEngine(
    config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
    adaptive_strategy=adaptive_strategy,
)

score = engine.score(
    memory,
    now=now,
    agent_id="assistant-1",
)
```

The adaptive strategy constructor accepts:

```python
AdaptiveStrategy(
    state_store: AdaptiveStateStore,
    feature_extractor: AdaptiveFeatureExtractor | None = None,
    *,
    baseline_model: AdaptiveModel | None = None,
    min_samples: int = 5,
)
```

### 8.1 Features

`AdaptiveFeatureExtractor` calculates four features:

| Feature | Meaning |
|---|---|
| `creation_age` | Normalized staleness based on age since creation |
| `last_access_age` | Normalized staleness based on age since last access, or creation |
| `importance` | The memory's importance value |
| `access_frequency` | Saturating normalization of access count |

The two age features use:

\[
\text{staleness}(d, \lambda) = 1 - e^{-\lambda d}
\]

where \(d\) is age in days. These features approach `1.0` as age grows and are `0.0` at age zero. Access frequency uses \(n/(n+5)\), matching the hybrid strategy's saturation form.

These are lifecycle features, not query-specific relevance features. The adaptive strategy does not inspect the current retrieval query or semantic similarity.

### 8.2 Model scoring

The strategy calculates a weighted sum of the extracted features and model bias, then applies the sigmoid function:

\[
z = b + \sum_i w_i x_i
\]

\[
S_{adaptive} = \frac{1}{1 + e^{-z}}
\]

The sigmoid maps the result to `[0.0, 1.0]`.

### 8.3 Baseline and activation threshold

The strategy loads the model for the supplied `agent_id` from its `AdaptiveStateStore`.

- If no model exists, it uses the baseline model.
- If the stored model has fewer than `min_samples` observations, it uses the baseline model.
- Once the stored model reaches `min_samples`, it becomes the active model.
- `min_samples` defaults to `5` and must be a positive integer.

The baseline model is a default `AdaptiveModel` unless one is supplied explicitly. The strategy does not train the model during scoring. Learning and model updates are handled by `AdaptiveLearningCoordinator` and the learner components documented in `ADAPTIVE_LEARNING.md`.

### 8.4 Per-agent state and batch scoring

The model is loaded using `agent_id`, so separate agent identifiers can have separate adaptive lifecycle models. `score_many()` loads the model once for the batch, then scores each eligible memory with that model. Each memory's explicit `decay_rate` is respected; otherwise the configured default is used.

Adaptive state persistence is separate from memory-record persistence. An adaptive state backend does not make `InMemoryStore` persistent.

## 9. Single and batch scoring behaviour

`score()` evaluates one memory. `score_many()` returns a dictionary mapping memory IDs to scores.

Batch scoring has two important behaviours:

1. Semantic and procedural memories without explicit `decay_rate` are assigned `1.0` directly.
2. With the adaptive strategy, the active model is loaded once and reused across eligible memories.

For non-adaptive strategies, `score_many()` delegates eligible records to `score()`. The exponential strategy caveat described above therefore also affects batch scoring in version `0.1.0`.

The engine does not update `Memory.access_count` or `last_accessed_at` while scoring. Access tracking is a separate operation, typically performed by calling `Memory.record_access()` and persisting the updated record through the store.

## 10. Using lifecycle scores in retrieval

`RetrievalEngine` can accept a `LifecycleEngine`. When configured, lifecycle scores are used as one ranking list alongside the configured retrieval rankers, and the rankings are combined by `RankFusion`.

This is an integration point, not a deletion policy. The lifecycle score influences retrieval ordering through rank fusion; it does not remove low-scoring memories from the store.

When the adaptive lifecycle strategy is used through retrieval, the retrieval call must provide `agent_id` so the lifecycle engine can select the correct agent-specific model.

See `ARCHITECTURE.md` for the complete retrieval pipeline and `DESIGN_DECISIONS.md` for broader architectural rationale.

## 11. Observability

When an `EventEmitter` is supplied, `LifecycleEngine` emits lifecycle events.

| Event | When emitted | Metadata |
|---|---|---|
| `lifecycle.scoring.started` | Before single-memory scoring | `memory_id`, `memory_type` |
| `lifecycle.scoring.completed` | After single-memory scoring | `memory_id`, `score`, `duration_ms` |
| `lifecycle.batch_scoring.started` | Before batch scoring | `memory_count` |
| `lifecycle.batch_scoring.completed` | After batch scoring | `memory_count`, `scored_count`, `duration_ms` |

The emitter is optional. Event observers should not be relied on to alter scoring results. See `observability` documentation for the observer interface and error handling.

## 12. Validation and timestamp requirements

Lifecycle scoring uses timezone-aware datetimes. Pass a UTC timestamp or another timezone-aware timestamp:

```python
from datetime import UTC, datetime

now = datetime.now(UTC)
```

Naive timestamps are rejected. Scoring strategies also reject a `now` value earlier than the timestamps used to calculate age.

Decay rates must be numeric, finite, and non-negative. Boolean values are rejected. The `Memory` model also validates its own `decay_rate` field.

## 13. Design guidance: category-aware lifecycle management

The project does not treat all memories as interchangeable records. Different memory types have different expected stability and utility patterns.

- Working memory is often tied to an active task and may become irrelevant when the task ends.
- Episodic memory describes particular experiences. Recency can matter, but importance and later access can also matter.
- Semantic memory represents generalized knowledge. It should not lose priority merely because time passes, although claims can become outdated or be explicitly corrected.
- Procedural memory represents reusable methods or skills. It should not decay solely due to age, although procedures can become obsolete when tools or environments change.

This policy motivates the persistent default for semantic and procedural records. It does not remove the need for explicit correction, invalidation, supersession, or deletion workflows in applications.

## 14. Current limitations

The following boundaries are important when integrating the current release:

- Lifecycle scoring returns a number; it does not perform retention or deletion actions.
- There is no automatic expiration, archival, invalidation, or unlearning workflow.
- The adaptive feature set is lifecycle-oriented and does not model query relevance.
- Adaptive models are scoped by `agent_id`; applications are responsible for choosing stable, appropriate identifiers.
- JSON and SQLite adaptive-state backends persist adaptive models, not the memory records themselves.
- The exponential strategy has the `agent_id` validation integration defect described in Section 6 in version `0.1.0`.

## 15. Contributor checklist

When changing lifecycle behaviour, document and test:

1. Which memory types are affected.
2. Whether the change affects score, validity, retention, or deletion.
3. How default and per-memory decay rates interact.
4. Whether `score()` and `score_many()` remain behaviourally consistent.
5. Whether timezone and timestamp validation remain correct.
6. Whether adaptive state remains correctly scoped by agent identifier.
7. Whether retrieval integration and rank fusion remain consistent.
8. Whether observability events retain stable names and metadata.
9. Whether public API changes are reflected in examples and documentation.

Prefer explicit, deterministic lifecycle policies. Never describe scoring as deletion, or a design aspiration as implemented functionality.

## Related documentation

- [Architecture](ARCHITECTURE.md)
- [Cognitive Architecture](COGNITIVE_ARCHITECTURE.md)
- [Adaptive Learning](ADAPTIVE_LEARNING.md)
- [Design Decisions](DESIGN_DECISIONS.md)
- [Roadmap](ROADMAP.md)
