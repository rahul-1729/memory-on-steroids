# Adaptive Learning

Adaptive learning allows Memory on Steroids to update an agent-specific lifecycle model from feedback about memory usefulness. The learned model changes how memories are prioritized by the adaptive lifecycle strategy.

The subsystem is intentionally separate from the agent's reasoning loop. It does not decide what feedback to collect, generate feedback automatically, or train a language model. The application supplies feedback and invokes the learning coordinator.

This document describes the implementation in version `0.1.0`.

## Purpose and scope

A fixed lifecycle policy applies the same scoring rules to every agent. An adaptive policy can learn from feedback and adjust the relative influence of lifecycle features.

The current implementation uses online logistic regression over four normalized features:

- `creation_age`
- `last_access_age`
- `importance`
- `access_frequency`

The model predicts a value between zero and one. The adaptive lifecycle strategy uses that prediction as a lifecycle score.

The adaptive subsystem has two related but distinct responsibilities:

1. **Learning:** `AdaptiveLearningCoordinator` extracts features, applies feedback through `AdaptiveLearner`, and saves the updated model.
2. **Scoring:** `AdaptiveStrategy` loads an agent's model and uses it to calculate lifecycle scores.

The application can use learning and scoring separately. A coordinator does not automatically attach an adaptive strategy to a lifecycle engine.

## Architecture

| Component | Responsibility |
| --- | --- |
| `AdaptiveFeedback` | Represents a usefulness label and confidence supplied by an application or feedback process. |
| `AdaptiveModel` | Stores the feature weights, bias, sample count, version, and update timestamp. |
| `AdaptiveFeatureExtractor` | Converts a memory and scoring context into four normalized lifecycle features. |
| `AdaptiveLearningConfig` | Configures the online learner's learning rate, regularization, gradient clipping, and minimum-sample setting. |
| `AdaptiveLearner` | Predicts usefulness and updates model parameters using online logistic regression. |
| `AdaptiveLearningCoordinator` | Coordinates feature extraction, learning, model loading, and persistence. |
| `AdaptiveStateStore` | Defines persistence operations for agent-specific adaptive models. |
| `AdaptiveStrategy` | Uses an agent-specific adaptive model to produce lifecycle scores. |

```mermaid
flowchart TD
    A[Application feedback] --> B[AdaptiveFeedback]
    M[Memory] --> C[AdaptiveFeatureExtractor]
    N[Scoring time and decay rate] --> C
    C --> D[Normalized lifecycle features]
    B --> E[AdaptiveLearningCoordinator]
    D --> E
    S[AdaptiveStateStore] <--> E
    E --> L[AdaptiveLearner]
    L --> U[Updated AdaptiveModel]
    U --> S

    S --> P[AdaptiveStrategy]
    M --> P
    N --> P
    P --> Q[Lifecycle score]
```

The diagram shows the conceptual relationship. In a learning call, the coordinator loads a model, extracts features, updates the model, and saves it. During lifecycle scoring, the strategy loads the active model and calculates a score.

## AdaptiveFeedback

`AdaptiveFeedback` represents feedback about one memory.

```python
from datetime import UTC, datetime
from uuid import UUID

from memory_on_steroids.models import AdaptiveFeedback
from memory_on_steroids.types import FeedbackSource

feedback = AdaptiveFeedback(
    memory_id=UUID(memory.id),
    usefulness=0.9,
    confidence=0.8,
    source=FeedbackSource.EXPLICIT,
    created_at=datetime.now(UTC),
)
```

Fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `memory_id` | `UUID` | Identifier of the memory being evaluated. |
| `usefulness` | `float` | Usefulness label in `[0, 1]`. |
| `confidence` | `float` | Confidence in the feedback label, in `[0, 1]`. |
| `source` | `FeedbackSource` | Origin category of the feedback. |
| `created_at` | `datetime` | Time at which the feedback was recorded. |
| `retrieval_id` | `UUID \| None` | Optional identifier linking the feedback to a retrieval event. |

`Memory.id` is a string, while `AdaptiveFeedback.memory_id` is a UUID. When creating feedback for an existing memory, convert the memory ID using `UUID(memory.id)`. This assumes the memory ID is a valid UUID string, which is the default for `Memory` instances created by the library.

Validation includes:

- `memory_id` must be a `UUID`.
- `usefulness` and `confidence` must be finite numeric values in `[0, 1]`.
- Boolean values are rejected for numeric fields.
- `source` must be a `FeedbackSource`.
- `retrieval_id` must be a UUID or `None`.
- `created_at` must be a timezone-aware `datetime`.

The model does not decide whether feedback is trustworthy. The application is responsible for deciding when feedback should be generated and what confidence to assign.

### Feedback source

Use the shared `FeedbackSource` enum rather than inventing string values. The enum is defined in `memory_on_steroids.types.feedback_source`.

The feedback source describes where the label came from. It does not change the learning algorithm in the current implementation. Confidence scales the feedback error during gradient calculation.

### Feedback semantics

The usefulness value is treated as a continuous target between zero and one. For example:

- `1.0`: strongly useful.
- `0.5`: intermediate or uncertain usefulness.
- `0.0`: not useful.

These are application-level interpretations. The package does not prescribe a universal labeling rubric.

Do not treat mere retrieval or exposure as proof that a memory was useful. If the application labels every retrieved memory as useful, the model will learn from a biased signal. A robust feedback policy should distinguish retrieval, actual use, user confirmation, task success, and explicit negative feedback.

## AdaptiveModel

`AdaptiveModel` stores the learned parameters.

```python
from memory_on_steroids.models import AdaptiveModel

model = AdaptiveModel()
```

Fields:

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `weights` | `dict[str, float]` | Default feature weights | One weight for each expected feature. |
| `bias` | `float` | `0.0` | Logistic-regression bias term. |
| `sample_count` | `int` | `0` | Number of feedback updates represented by the model. |
| `version` | `int` | `1` | Model version field. |
| `updated_at` | `datetime` | Current UTC time | Last model update timestamp. |

The model requires exactly these four weight keys:

```python
{
    "creation_age",
    "last_access_age",
    "importance",
    "access_frequency",
}
```

The default weights are:

```python
{
    "creation_age": -0.4,
    "last_access_age": -0.6,
    "importance": 0.6,
    "access_frequency": 0.4,
}
```

These values are an initial baseline, not weights learned from the application's data.

Validation:

- `weights` must be a dictionary containing exactly the expected feature names.
- Each weight must be numeric and finite. Boolean values are rejected.
- `bias` must be numeric and finite. Boolean values are rejected.
- `sample_count` must be a non-negative integer, not a boolean.
- `version` must be a positive integer, not a boolean.
- `updated_at` must be a timezone-aware datetime.

The dataclass is mutable. State-store implementations may return copies or reconstructed models, so callers should save updated models through the state-store interface rather than assuming an in-memory reference is shared.

## Feature extraction

`AdaptiveFeatureExtractor` converts a memory into a dictionary of normalized lifecycle features.

```python
from datetime import UTC, datetime

from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor

extractor = AdaptiveFeatureExtractor()

features = extractor.extract(
    memory,
    now=datetime.now(UTC),
    decay_rate=0.1,
)
```

The method requires:

- A `Memory` instance.
- A timezone-aware `now` timestamp.
- A finite, non-negative numeric `decay_rate`. Boolean values are rejected.
- `now` must not be earlier than the memory creation time or its last-access time.

If `memory.last_accessed_at` is `None`, the extractor uses `memory.created_at` as the last-access timestamp.

### Feature definitions

#### Creation age

Creation age represents how old the memory is, transformed into a value between zero and one.

Let \(t_c\) be the memory creation time, \(t\) the scoring time, and \(\lambda\) the decay rate:

\[
age_c = \frac{t-t_c}{86400}
\]

\[
creation\_age = 1-e^{-\lambda age_c}
\]

The number of seconds is converted to days. The transformation increases with age and approaches one asymptotically.

#### Last-access age

Last-access age measures time since the memory was last accessed, using the same transformation:

\[
age_a = \frac{t-t_a}{86400}
\]

\[
last\_access\_age = 1-e^{-\lambda age_a}
\]

If the memory has never been accessed, creation time is used as \(t_a\).

#### Importance

Importance is taken directly from `Memory.importance`, which is already constrained to `[0, 1]`.

\[
importance = memory.importance
\]

#### Access frequency

Access frequency is a saturating transformation of the memory's access count:

\[
access\_frequency =
\frac{access\_count}{access\_count+5}
\]

The saturation constant is `5`, defined by `AdaptiveFeatureExtractor.ACCESS_SATURATION`.

The feature increases with access count but approaches one instead of growing without bound.

### Returned feature dictionary

```python
{
    "creation_age": 0.25,
    "last_access_age": 0.10,
    "importance": 0.80,
    "access_frequency": 0.60,
}
```

The values above are illustrative. The extractor returns exactly the four feature keys and values derived from the supplied memory and scoring context.

### Interpretation

The features are lifecycle-oriented. They describe age, recency, importance, and access frequency.

They are not query-specific relevance features. The current adaptive model does not learn whether a memory is relevant to a particular query, whether its content matches a query, or whether it is semantically similar to another memory.

The `decay_rate` parameter affects the age features. It does not directly multiply the final score.

## AdaptiveLearner

`AdaptiveLearner` performs online logistic regression.

```python
from memory_on_steroids.adaptive.learner import AdaptiveLearner

learner = AdaptiveLearner()
```

An optional `AdaptiveLearningConfig` controls the update behavior.

```python
from memory_on_steroids.adaptive.learner import (
    AdaptiveLearner,
    AdaptiveLearningConfig,
)

config = AdaptiveLearningConfig(
    learning_rate=0.01,
    regularization=0.001,
    max_gradient_norm=1.0,
    min_samples=5,
)

learner = AdaptiveLearner(config=config)
```

### Configuration

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `learning_rate` | `0.01` | Step size for gradient descent. Must be finite and positive. |
| `regularization` | `0.001` | L2-style weight penalty coefficient. Must be finite and non-negative. |
| `max_gradient_norm` | `1.0` | Maximum allowed combined gradient norm before clipping. Must be finite and positive. |
| `min_samples` | `5` | Positive integer configuration field. |

Numeric boolean values are rejected. `min_samples` must be a positive integer.

**Implementation note:** the current `AdaptiveLearner` update path does not use `AdaptiveLearningConfig.min_samples` to gate training. The minimum-sample gate used for adaptive lifecycle scoring is a separate `min_samples` parameter on `AdaptiveStrategy`. Do not assume the learner's configuration field controls when the lifecycle strategy starts using the learned model.

### Prediction

The learner calculates a weighted sum:

\[
z = b + \sum_i w_i x_i
\]

where \(b\) is the model bias, \(w_i\) is a feature weight, and \(x_i\) is the corresponding feature value.

It then applies the sigmoid function:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

The result is in `(0, 1)` and can be interpreted as the model's predicted usefulness value.

```python
prediction = learner.predict(model, features)
```

The learner validates that the feature dictionary contains exactly the four expected feature names. Every feature value must be finite and in `[0, 1]`.

### Gradient calculation

Let:

- \(\hat{y}\) be the predicted usefulness.
- \(y\) be the feedback usefulness.
- \(c\) be feedback confidence.
- \(x_i\) be feature \(i\).
- \(w_i\) be its current weight.
- \(\lambda_r\) be the regularization coefficient.

The prediction error is:

\[
e = \hat{y} - y
\]

For each weight, the implementation calculates:

\[
g_i = c e x_i + \lambda_r w_i
\]

The bias gradient is:

\[
g_b = c e
\]

Confidence scales the prediction-error contribution. The regularization term is applied to weights, not to the bias.

```python
weight_gradients, bias_gradient = learner.calculate_gradients(
    model,
    features,
    feedback,
)
```

### Gradient clipping

The learner calculates the combined L2 norm of the weight gradients and bias gradient:

\[
\|g\|_2 =
\sqrt{\sum_i g_i^2 + g_b^2}
\]

If this norm exceeds `max_gradient_norm`, all gradients are scaled by:

\[
factor = \frac{max\_gradient\_norm}{\|g\|_2}
\]

This limits the magnitude of a single update.

### Parameter update

The learner applies gradient descent:

\[
w_i' = w_i - \eta g_i
\]

\[
b' = b - \eta g_b
\]

where \(\eta\) is the learning rate.

The returned `AdaptiveModel` contains the updated weights and bias, increments `sample_count` by one, preserves the model version, and sets `updated_at` to the current UTC time.

```python
updated_model = learner.update(
    model,
    features,
    feedback,
)
```

The learner returns a new model rather than mutating the supplied model in place.

## AdaptiveLearningCoordinator

The coordinator connects feedback, feature extraction, learning, and persistence.

```python
from memory_on_steroids.adaptive.coordinator import (
    AdaptiveLearningCoordinator,
)
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)

state_store = InMemoryAdaptiveStateStore()

coordinator = AdaptiveLearningCoordinator(
    learner=AdaptiveLearner(),
    feature_extractor=AdaptiveFeatureExtractor(),
    state_store=state_store,
)
```

Constructor dependencies:

- `learner`: an `AdaptiveLearner`.
- `feature_extractor`: an `AdaptiveFeatureExtractor`.
- `state_store`: an `AdaptiveStateStore`.
- `event_emitter`: optional `EventEmitter`.

### `learn()`

```python
updated_model = coordinator.learn(
    memory,
    feedback,
    agent_id="agent-123",
    now=current_time,
    decay_rate=0.1,
)
```

The method requires:

- A `Memory` instance.
- An `AdaptiveFeedback` instance.
- `agent_id`, used to load and save the agent-specific model.
- A timezone-aware `now` timestamp, validated by feature extraction.
- A finite non-negative `decay_rate`, validated by feature extraction.

Before learning, the coordinator checks that:

```python
str(feedback.memory_id) == memory.id
```

If the feedback refers to another memory, it raises `ValueError`.

The learning flow is:

1. Emit `adaptive_learning.started`, if an emitter is configured.
2. Load the model for `agent_id`.
3. Create a default `AdaptiveModel` if no model exists.
4. Extract the memory's lifecycle features.
5. Call `AdaptiveLearner.update()`.
6. Emit `adaptive_learning.feedback_processed`.
7. Save the updated model through `AdaptiveStateStore`.
8. Emit `adaptive_learning.completed`.
9. Return the updated model.

The coordinator catches exceptions during the learning operation, emits `adaptive_learning.failed` when possible, and re-raises the original exception.

The coordinator does not verify that the memory exists in a particular `MemoryStore`. It receives a `Memory` object directly and checks that the feedback ID matches it.

### Example feedback and learning call

```python
from datetime import UTC, datetime
from uuid import UUID

from memory_on_steroids.models import AdaptiveFeedback
from memory_on_steroids.types import FeedbackSource

feedback = AdaptiveFeedback(
    memory_id=UUID(memory.id),
    usefulness=0.95,
    confidence=0.9,
    source=FeedbackSource.EXPLICIT,
    created_at=datetime.now(UTC),
)

updated_model = coordinator.learn(
    memory,
    feedback,
    agent_id="agent-123",
    now=datetime.now(UTC),
    decay_rate=0.1,
)
```

The example assumes `memory.id` is a UUID-formatted string. Use a feedback source value defined by the `FeedbackSource` enum in your installed version.

## Adaptive state persistence

`AdaptiveStateStore` defines the persistence contract:

```python
from abc import ABC, abstractmethod
from memory_on_steroids.models import AdaptiveModel


class AdaptiveStateStore(ABC):
    @abstractmethod
    def load(self, agent_id: str) -> AdaptiveModel | None:
        ...

    @abstractmethod
    def save(self, agent_id: str, model: AdaptiveModel) -> None:
        ...

    @abstractmethod
    def reset(self, agent_id: str) -> bool:
        ...
```

The methods operate on one agent's adaptive model:

- `load()` returns the model or `None` if no model exists.
- `save()` stores the supplied model.
- `reset()` removes the model and returns whether one was removed.

The state store persists adaptive model parameters. It does **not** store the agent's `Memory` records.

### In-memory state

```python
from memory_on_steroids.adaptive.state.in_memory import (
    InMemoryAdaptiveStateStore,
)

state_store = InMemoryAdaptiveStateStore()
```

This backend is process-local. It deep-copies models when saving and loading, so changes to a returned model do not mutate the stored state unless the model is saved again.

Use it for tests, experiments, or applications that do not need adaptive state to survive process restarts.

### JSON state

```python
from memory_on_steroids.adaptive.state.json import JSONAdaptiveStateStore

state_store = JSONAdaptiveStateStore("data/adaptive_state.json")
```

The JSON backend stores models for multiple agent IDs in one file. It records a storage-format version and serializes weights, bias, sample count, model version, and update timestamp.

When writing, it:

1. Creates the parent directory if needed.
2. Writes to a temporary file in the destination directory.
3. Flushes and calls `fsync()` on the temporary file.
4. Replaces the target file with the temporary file.
5. Cleans up a leftover temporary file if necessary.

The replacement strategy helps avoid exposing a partially written target file. It is not a multi-writer locking or transaction-coordination mechanism. Concurrent writers can still race while reading and replacing the shared file.

The backend rejects invalid JSON, an invalid top-level structure, an unsupported storage version, and malformed model data.

### SQLite state

```python
from memory_on_steroids.adaptive.state.sqlite import SQLiteAdaptiveStateStore

state_store = SQLiteAdaptiveStateStore("data/adaptive_state.db")
```

The SQLite backend creates an `adaptive_models` table with `agent_id` as the primary key. It stores model weights as JSON text and the remaining fields in columns.

It opens a SQLite connection for each operation. The special `":memory:"` database path is rejected because separate per-operation connections would not share the same in-memory database. Use `InMemoryAdaptiveStateStore` for process-local state.

### Choosing a backend

| Backend | Survives restart? | Typical use |
| --- | --- | --- |
| `InMemoryAdaptiveStateStore` | No | Tests and local experiments |
| `JSONAdaptiveStateStore` | Yes, in a file | Simple single-process persistence |
| `SQLiteAdaptiveStateStore` | Yes, in a database file | Local persistent state with structured storage |

These backends persist adaptive model state only. They do not make `InMemoryStore` memory records durable.

## AdaptiveStrategy

`AdaptiveStrategy` implements the lifecycle scoring interface using an agent-specific adaptive model.

```python
from memory_on_steroids.lifecycle.strategies.adaptive import AdaptiveStrategy

adaptive_strategy = AdaptiveStrategy(
    state_store=state_store,
    min_samples=5,
)
```

Parameters:

- `state_store`: required `AdaptiveStateStore`.
- `feature_extractor`: optional `AdaptiveFeatureExtractor`; a default extractor is created when omitted.
- `baseline_model`: optional `AdaptiveModel`; a default model is used when omitted.
- `min_samples`: minimum model sample count required before the strategy uses the stored learned model. Default: `5`. Must be a positive integer, and booleans are rejected.

### Model selection

For a given agent, the strategy loads the model from the state store.

- If no model exists, it uses the baseline model.
- If the stored model's `sample_count` is below `min_samples`, it uses the baseline model.
- Once the stored model reaches `min_samples`, it uses the stored model.

This is a scoring-time gate. It is distinct from the learner's `AdaptiveLearningConfig.min_samples` field.

### Scoring

The strategy extracts the same four lifecycle features and calculates:

\[
score = \sigma\left(
bias + \sum_i weight_i \cdot feature_i
\right)
\]

The result is a value between zero and one.

`score()` accepts one memory and requires an `agent_id` in the current implementation. `score_many()` accepts a sequence of memories and an agent ID, loads the active model once, then scores each memory.

The strategy uses the memory's own `decay_rate` when one is set; otherwise, batch scoring uses the supplied default decay rate for that memory.

### Connecting it to LifecycleEngine

The adaptive strategy must be explicitly injected into the lifecycle engine:

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.types import DecayStrategy

adaptive_strategy = AdaptiveStrategy(
    state_store=state_store,
    min_samples=5,
)

lifecycle_engine = LifecycleEngine(
    config=MemoryConfig(
        decay_strategy=DecayStrategy.ADAPTIVE,
    ),
    adaptive_strategy=adaptive_strategy,
)
```

The engine registers the adaptive strategy only when it is supplied. Configuring `DecayStrategy.ADAPTIVE` without injecting an `AdaptiveStrategy` does not create a state store or learner automatically.

When adaptive lifecycle scoring is used, supply an agent ID to the lifecycle scoring call. `RetrievalEngine.retrieve()` also accepts `agent_id` and passes it through to lifecycle scoring when a lifecycle engine is configured.

## Multi-agent isolation

Adaptive models are keyed by `agent_id` in the state store. Each agent therefore has a separate model record.

For example:

```python
model_a = state_store.load("agent-a")
model_b = state_store.load("agent-b")
```

Learning for one agent loads and updates that agent's model. It does not intentionally update another agent's record.

The application is responsible for choosing stable, correctly scoped agent identifiers. If multiple independent users share the same `agent_id`, they will share the same adaptive model. Avoid using a global identifier when the intended learning scope is per user, tenant, or agent instance.

## Observability

When an `EventEmitter` is supplied to `AdaptiveLearningCoordinator`, it emits:

| Event | When | Metadata |
| --- | --- | --- |
| `adaptive_learning.started` | Learning operation begins. | `agent_id`, `memory_id` |
| `adaptive_learning.feedback_processed` | Learner returns an updated model. | `agent_id`, `memory_id` |
| `adaptive_learning.completed` | Updated model is saved successfully. | `agent_id`, `memory_id`, `duration_ms` |
| `adaptive_learning.failed` | An exception is caught during learning. | `agent_id`, `memory_id`, `error_type`, `duration_ms` |

The `feedback_processed` event occurs before persistence. The `completed` event occurs after `state_store.save()` succeeds.

The coordinator re-raises the original exception after attempting to emit a failure event. Observer exceptions are isolated by `EventEmitter`.

The adaptive strategy itself does not emit adaptive-learning events in the current implementation.

See [Observability](observability.md) for the event emitter and observer contract.

## Practical learning workflow

A typical application workflow is:

1. Store a memory using a `MemoryStore`.
2. Retrieve memories as part of an application task.
3. Determine whether a particular memory was useful using application logic or explicit user feedback.
4. Construct an `AdaptiveFeedback` object for that memory.
5. Call `AdaptiveLearningCoordinator.learn()` with the correct agent ID and scoring context.
6. Persist the updated model through the configured `AdaptiveStateStore`.
7. Let `AdaptiveStrategy` use the stored model after its minimum-sample threshold is reached.

The package does not automatically connect retrieval results to feedback. The application must decide what constitutes a meaningful feedback signal and call the coordinator.

## Example: end-to-end setup

```python
from datetime import UTC, datetime
from uuid import UUID

from memory_on_steroids.adaptive.coordinator import (
    AdaptiveLearningCoordinator,
)
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import (
    AdaptiveLearner,
    AdaptiveLearningConfig,
)
from memory_on_steroids.adaptive.state.sqlite import SQLiteAdaptiveStateStore
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.lifecycle.strategies.adaptive import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.models import AdaptiveFeedback
from memory_on_steroids.types import DecayStrategy, FeedbackSource

agent_id = "agent-123"
state_store = SQLiteAdaptiveStateStore("data/adaptive_state.db")
feature_extractor = AdaptiveFeatureExtractor()

learner = AdaptiveLearner(
    config=AdaptiveLearningConfig(
        learning_rate=0.01,
        regularization=0.001,
        max_gradient_norm=1.0,
    )
)

coordinator = AdaptiveLearningCoordinator(
    learner=learner,
    feature_extractor=feature_extractor,
    state_store=state_store,
)

adaptive_strategy = AdaptiveStrategy(
    state_store=state_store,
    feature_extractor=feature_extractor,
    min_samples=5,
)

lifecycle_engine = LifecycleEngine(
    config=MemoryConfig(
        decay_strategy=DecayStrategy.ADAPTIVE,
    ),
    adaptive_strategy=adaptive_strategy,
)

# Assume `memory` is an existing Memory whose ID is UUID-formatted.
feedback = AdaptiveFeedback(
    memory_id=UUID(memory.id),
    usefulness=0.9,
    confidence=0.85,
    source=FeedbackSource.EXPLICIT,
    created_at=datetime.now(UTC),
)

updated_model = coordinator.learn(
    memory,
    feedback,
    agent_id=agent_id,
    now=datetime.now(UTC),
    decay_rate=0.1,
)

# The lifecycle engine can now use the stored model once it has
# reached the AdaptiveStrategy min_samples threshold.
score = lifecycle_engine.score(
    memory,
    now=datetime.now(UTC),
    agent_id=agent_id,
)
```

This example shows the intended wiring. It assumes the memory ID is UUID-formatted and the configured `FeedbackSource` member exists in the installed version. A newly created model has `sample_count=1` after the first learning update, so the adaptive strategy continues using its baseline until the stored model reaches the configured threshold.

## Design considerations and limitations

### Feedback quality

The learner optimizes against the usefulness labels it receives. Biased, noisy, delayed, or inconsistent feedback can lead to poor lifecycle scores.

Confidence reduces the influence of the prediction error, but it does not correct systematic labeling bias.

### Lifecycle features, not query relevance

The model uses age, last-access age, importance, and access frequency. It does not include query-memory similarity, task outcome, semantic content, or retrieval context as model features.

The learned score is therefore a lifecycle-priority estimate, not a query-specific relevance score.

### Model calibration

The sigmoid output is mathematically bounded between zero and one, but the implementation does not provide a separate probability-calibration procedure. Do not interpret the output as a statistically calibrated probability without validating it.

### Agent identity and data isolation

State is keyed by agent ID. Incorrect identifier scoping can mix feedback from unrelated agents. Applications should design agent IDs around their privacy and tenancy model.

### Persistence and concurrency

JSON and SQLite state stores provide local persistence, but they do not constitute a distributed learning service. The JSON backend does not coordinate concurrent writers. Applications with concurrent workers should consider the consistency and update-conflict behavior of their chosen state backend.

### No automatic feedback collection

The coordinator does not observe user behavior or infer usefulness automatically. Applications must collect, validate, and submit feedback.

### No automatic lifecycle wiring

Creating a coordinator does not enable adaptive lifecycle scoring. The application must construct an `AdaptiveStrategy` and inject it into `LifecycleEngine`.

### No model version migration framework

`AdaptiveModel.version` is stored, but the current state-store implementations do not provide a general migration framework for evolving feature schemas or model formats. Changes to feature definitions or model structure require deliberate compatibility planning.

## Related documentation

- [Memory lifecycle](../concepts/memory-lifecycle.md): lifecycle strategies and scoring.
- [Retrieval](retrieval.md): retrieval orchestration and lifecycle ranking integration.
- [Ranking](ranking.md): lexical, semantic, and fused relevance ranking.
- [Consolidation](consolidation.md): transforming episodic memories into semantic memories.
- [Observability](observability.md): event emission and observer behavior.
- [Storage](storage.md): memory-record persistence, distinct from adaptive-state persistence.
