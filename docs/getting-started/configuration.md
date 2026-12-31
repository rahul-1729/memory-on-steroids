# Configuration

Memory on Steroids is configured primarily by constructing the components your application needs and passing them to the relevant engine. The current release does not expose one global configuration object that controls every subsystem.

This guide documents the configuration objects and constructor options available in version `0.1.0`. Defaults and validation behaviour are based on the current implementation.

## 1. Configuration overview

The package uses explicit configuration at component boundaries:

| Component | Configuration mechanism | Responsibility |
|---|---|---|
| Memory lifecycle | `MemoryConfig` | Default decay strategy, default decay rate, and decay enablement |
| Retrieval | `RetrievalEngine` constructor | Store, rankers, lifecycle engine, fusion, weights, and event emitter |
| Rank fusion | `RankFusion` constructor | Reciprocal Rank Fusion constant `k` |
| Adaptive lifecycle | `AdaptiveStrategy` constructor | Adaptive state store, feature extractor, baseline model, and minimum sample count |
| Adaptive learning | Coordinator and learner constructors | Learning components and update behaviour |
| Consolidation | Engine and provider constructors | Candidate selection, grouping, provider, and event emitter |

There is no single `MemoryConfig` for all of these components. `MemoryConfig` specifically configures lifecycle behaviour.

## 2. Lifecycle configuration with `MemoryConfig`

`MemoryConfig` is defined in `memory_on_steroids.config`.

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.types import DecayStrategy

config = MemoryConfig(
    decay_strategy=DecayStrategy.HYBRID,
    default_decay_rate=0.1,
    enable_decay=True,
)
```

### Available fields

| Field | Type | Default | Meaning |
|---|---|---:|---|
| `decay_strategy` | `DecayStrategy` | `DecayStrategy.HYBRID` | Strategy used to calculate lifecycle priority |
| `default_decay_rate` | `float` | `0.1` | Default non-negative decay rate used when a memory has no override |
| `enable_decay` | `bool` | `True` | Whether lifecycle decay scoring is enabled |

`MemoryConfig` is a frozen dataclass. Its fields cannot be reassigned after construction.

### Decay strategies

The `DecayStrategy` enum currently defines:

```python
from memory_on_steroids.types import DecayStrategy

DecayStrategy.EXPONENTIAL
DecayStrategy.HYBRID
DecayStrategy.ADAPTIVE
```

- `EXPONENTIAL`: uses an exponential time-decay strategy.
- `HYBRID`: combines temporal signals with importance and access-frequency protection.
- `ADAPTIVE`: uses an injected adaptive lifecycle strategy.

Selecting `ADAPTIVE` requires an `AdaptiveStrategy` instance to be supplied to `LifecycleEngine`. The enum value alone does not construct or configure an adaptive learner.

### Validation

`MemoryConfig` validates its fields during construction:

- `decay_strategy` must be a `DecayStrategy` enum member.
- `default_decay_rate` must be numeric, finite, and non-negative.
- Boolean values are rejected as decay rates even though `bool` is a subclass of `int` in Python.
- `enable_decay` must be a boolean.

Invalid values raise `TypeError` or `ValueError`, depending on the validation failure.

## 3. Constructing a lifecycle engine

Pass the configuration to `LifecycleEngine`:

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.types import DecayStrategy

config = MemoryConfig(
    decay_strategy=DecayStrategy.HYBRID,
    default_decay_rate=0.1,
    enable_decay=True,
)

lifecycle = LifecycleEngine(config=config)
```

The engine registers the exponential and hybrid strategies. An adaptive strategy is registered only when it is supplied:

```python
from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.lifecycle.strategies.adaptive import AdaptiveStrategy

adaptive_strategy = AdaptiveStrategy(
    state_store=InMemoryAdaptiveStateStore(),
    min_samples=5,
)

lifecycle = LifecycleEngine(
    config=config,
    adaptive_strategy=adaptive_strategy,
)
```

The adaptive strategy uses the baseline model until the agent's persisted model reaches the configured minimum sample count.

## 4. Per-memory decay-rate overrides

A `Memory` can specify its own `decay_rate`:

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType

memory = Memory(
    content="A temporary task-specific note.",
    memory_type=MemoryType.WORKING,
    decay_rate=0.25,
)
```

When a memory has a non-`None` `decay_rate`, lifecycle scoring uses that value instead of `MemoryConfig.default_decay_rate`.

When `decay_rate` is `None`, the configured default is used for memory types subject to decay.

Semantic and procedural memories receive a lifecycle score of `1.0` by default when their per-memory `decay_rate` is `None`. Supplying a per-memory rate opts that memory into decay scoring.

A decay rate is a non-negative numeric parameter. Its practical effect depends on the selected lifecycle strategy and the age/access features used by that strategy.

## 5. Disabling decay

To disable decay scoring through lifecycle configuration:

```python
config = MemoryConfig(
    decay_strategy=DecayStrategy.HYBRID,
    default_decay_rate=0.1,
    enable_decay=False,
)
```

With decay disabled, `LifecycleEngine` returns a score of `1.0` for each memory. This does not delete, archive, or otherwise mutate memory records. It also does not disable lexical or semantic ranking in a retrieval engine.

## 6. Retrieval configuration

`RetrievalEngine` accepts the store and optional ranking components:

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.retrieval.bm25 import BM25Ranker

retriever = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)
```

The constructor supports these arguments:

| Argument | Default | Purpose |
|---|---|---|
| `store` | Required | A `MemoryStore` implementation |
| `ranker` | `None` | One `MemoryRanker` |
| `lifecycle_engine` | `None` | Optional lifecycle ranking source |
| `rank_fusion` | `None` | A `RankFusion`; defaults to `RankFusion()` |
| `rankers` | `None` | A list of `MemoryRanker` implementations |
| `ranking_weights` | `None` | Optional weight for each ranking source |
| `event_emitter` | `None` | Optional observability event emitter |

Supply either `ranker` or `rankers`, not both.

### Multiple rankers

Use `rankers` to combine multiple ranking methods:

```python
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine

retriever = RetrievalEngine(
    store=store,
    rankers=[
        BM25Ranker(),
        # Add another MemoryRanker implementation here.
    ],
)
```

The comment is an extension point, not a built-in provider. A custom ranker must implement the `MemoryRanker` interface.

### Ranking weights

When `ranking_weights` is supplied, it must contain one weight for every configured ranker, plus one additional weight if a lifecycle engine is configured.

For example, two rankers and one lifecycle engine require three weights:

```python
retriever = RetrievalEngine(
    store=store,
    rankers=[
        BM25Ranker(),
        custom_ranker,
    ],
    lifecycle_engine=lifecycle,
    ranking_weights=[1.0, 0.8, 0.5],
)
```

Weights must be numeric, finite, and non-negative. Boolean values are rejected. If weights are omitted, `RankFusion` uses equal weights.

Weights are contribution multipliers in weighted Reciprocal Rank Fusion. They are not probabilities or confidence values.

## 7. Rank-fusion configuration

`RankFusion` accepts the `k` parameter:

```python
from memory_on_steroids.retrieval.fusion import RankFusion

fusion = RankFusion(k=60)
```

The default is `60`. `k` must be a non-negative integer; booleans are rejected.

The weighted Reciprocal Rank Fusion contribution for a memory at one-based rank \(r\) is:

\[
\frac{w}{k+r}
\]

where \(w\) is the weight for that ranking list. Contributions for the same memory are summed across ranking lists.

## 8. Adaptive lifecycle configuration

`AdaptiveStrategy` requires an `AdaptiveStateStore`:

```python
from memory_on_steroids.adaptive.state.sqlite import (
    SQLiteAdaptiveStateStore,
)
from memory_on_steroids.lifecycle.strategies.adaptive import AdaptiveStrategy

state_store = SQLiteAdaptiveStateStore("adaptive_state.db")

adaptive_strategy = AdaptiveStrategy(
    state_store=state_store,
    min_samples=5,
)
```

Its constructor accepts:

| Argument | Default | Purpose |
|---|---|---|
| `state_store` | Required | Store for per-agent adaptive models |
| `feature_extractor` | `None` | Feature extractor; a default extractor is created when omitted |
| `baseline_model` | `None` | Baseline `AdaptiveModel`; a default model is created when omitted |
| `min_samples` | `5` | Minimum sample count required before a stored model is used |

`min_samples` must be an integer of at least 1; booleans are rejected.

Adaptive state persistence is separate from ordinary memory-record persistence. Choosing SQLite here does not make an `InMemoryStore` durable.

## 9. Adaptive learning configuration is separate

The adaptive lifecycle strategy's `min_samples` setting is distinct from any minimum-sample setting used by the learning component. Do not assume that similarly named values in separate components are shared automatically.

The learning coordinator is assembled from explicit components such as a learner, feature extractor, and adaptive state store. Feedback is provided by the application. See [Adaptive Learning](../ADAPTIVE_LEARNING.md) for the complete learning workflow and the exact APIs.

## 10. Consolidation configuration

The consolidation workflow is also assembled from components rather than a global configuration object. `ConsolidationEngine` receives a candidate selector, memory grouper, and consolidation provider, with an optional event emitter.

A threshold grouper is configured with a similarity provider and threshold:

```python
from memory_on_steroids.consolidation.threshold_grouper import (
    ThresholdMemoryGrouper,
)

grouper = ThresholdMemoryGrouper(
    similarity_provider=similarity_provider,
    threshold=0.8,
)
```

The similarity provider is an application-supplied implementation. The core package does not provide a default embedding service or LLM consolidation provider.

See the consolidation documentation for the complete pipeline and validation rules.

## 11. Configuration principles

A few practical principles help avoid common integration mistakes:

1. **Configure only the components you use.** A basic store and BM25 ranker do not require adaptive learning or consolidation.
2. **Keep memory and adaptive-state persistence separate.** They solve different storage problems.
3. **Use explicit lifecycle configuration.** Do not assume the selected decay strategy is automatically adaptive.
4. **Pass an adaptive strategy when selecting `DecayStrategy.ADAPTIVE`.**
5. **Match ranking weights to ranking sources.** Include the lifecycle ranking source when a lifecycle engine is configured.
6. **Treat weights as ranking contributions.** Tune them with evaluation data.
7. **Keep provider integrations outside the core.** Inject custom rankers, embedding providers, similarity providers, and consolidation providers through their interfaces.

## Next steps

- [Installation](installation.md)
- [Quickstart](quickstart.md)
- [Architecture](../ARCHITECTURE.md)
- [Memory Lifecycle](../MEMORY_LIFECYCLE.md)
- [Adaptive Learning](../ADAPTIVE_LEARNING.md)
