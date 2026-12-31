# Adaptive Learning

This document describes the adaptive-learning subsystem implemented in Memory on Steroids. It covers the feedback model, feature extraction, online learner, per-agent model state, persistence backends, and the connection between learned models and lifecycle scoring.

Adaptive learning is optional. The library does not collect feedback automatically, decide whether a memory was useful, or provide an LLM-based evaluator. The integrating application is responsible for producing meaningful feedback and calling the learning coordinator.

## 1. Purpose and scope

A fixed lifecycle policy applies the same scoring assumptions to every agent. Adaptive lifecycle scoring allows an agent's model to adjust the relative influence of memory age, recency of access, importance, and access frequency based on feedback about memory usefulness.

The current implementation uses online logistic regression. Each feedback event updates one agent-specific `AdaptiveModel`. During lifecycle scoring, the model converts four normalized memory features into a score between zero and one.

The subsystem has two distinct responsibilities:

1. **Learning:** update model parameters from a memory and its usefulness feedback.
2. **Scoring:** use the persisted model to calculate lifecycle priority for memories.

These responsibilities are related but separate. `AdaptiveLearningCoordinator` performs learning and persistence. `AdaptiveStrategy` reads model state and scores memories. Neither component owns the memory records themselves.

## 2. Components

| Component | Responsibility |
| --- | --- |
| `AdaptiveFeedback` | Represents a usefulness signal for one memory. |
| `AdaptiveModel` | Stores feature weights, bias, sample count, version, and update time. |
| `AdaptiveFeatureExtractor` | Converts a memory into four normalized lifecycle features. |
| `AdaptiveLearningConfig` | Configures learning rate, regularization, gradient clipping, and minimum sample count. |
| `AdaptiveLearner` | Predicts usefulness and updates model parameters using online logistic regression. |
| `AdaptiveLearningCoordinator` | Loads model state, extracts features, applies a learning update, and saves the result. |
| `AdaptiveStateStore` | Defines the persistence interface for adaptive models. |
| `InMemoryAdaptiveStateStore` | Stores model state in process memory. |
| `JSONAdaptiveStateStore` | Persists model state in a JSON file. |
| `SQLiteAdaptiveStateStore` | Persists model state in SQLite. |
| `AdaptiveStrategy` | Uses an agent's learned model to produce lifecycle scores. |

## 3. Feedback model

`AdaptiveFeedback` is defined in `memory_on_steroids.models.adaptive` and represents an observed usefulness signal.

Its fields are:

| Field | Type | Meaning |
| --- | --- | --- |
| `memory_id` | `UUID` | Identifier of the memory being evaluated. |
| `usefulness` | `float` | Target usefulness value in the inclusive range `[0.0, 1.0]`. |
| `confidence` | `float` | Strength assigned to this feedback, in `[0.0, 1.0]`. |
| `source` | `FeedbackSource` | Origin/category of the feedback. |
| `created_at` | `datetime` | Time at which the feedback was recorded; must be timezone-aware. |
| `retrieval_id` | `UUID \| None` | Optional identifier linking feedback to a retrieval event. |

`FeedbackSource` currently defines:

- `EXPLICIT_USER`
- `HUMAN_EVALUATION`
- `AGENT_OUTCOME`
- `TASK_OUTCOME`

The model validates types and ranges. It does not infer usefulness from the source or automatically change confidence based on the source.

### Feedback quality

Feedback quality is a responsibility of the application. A memory being retrieved does not, by itself, establish that it was useful. A useful signal should represent an outcome that is meaningfully related to the memory's contribution to a task.

Examples of possible signals include an explicit user rating, a human evaluation, or a task outcome attributed to the memory. The application should avoid treating mere exposure, retrieval, or display as positive feedback.

`confidence` scales the learning error. Low-confidence feedback has less influence on the update; a confidence of zero produces no error-driven update, although regularization can still affect the weights.

### Memory identifier conversion

`Memory.id` is a string, while `AdaptiveFeedback.memory_id` is a `UUID`. When constructing feedback from a memory, convert its identifier explicitly:

```python
from uuid import UUID

feedback = AdaptiveFeedback(
    memory_id=UUID(memory.id),
    usefulness=0.9,
    confidence=0.8,
    source=FeedbackSource.EXPLICIT_USER,
    created_at=now,
)
```

The coordinator checks that `str(feedback.memory_id) == memory.id` before learning.

## 4. Feature extraction

`AdaptiveFeatureExtractor.extract(memory, *, now, decay_rate)` returns exactly four normalized features:

| Feature | Definition | Interpretation |
| --- | --- | --- |
| `creation_age` | `1 - exp(-decay_rate * creation_age_days)` | Normalized age since creation. |
| `last_access_age` | `1 - exp(-decay_rate * last_access_age_days)` | Normalized time since last access. |
| `importance` | `float(memory.importance)` | The memory's stored importance. |
| `access_frequency` | `access_count / (access_count + 5)` | Saturating transform of access count. |

If `last_accessed_at` is `None`, the extractor uses `created_at` as the last-access timestamp. Both age features approach one as their corresponding age increases. With a zero decay rate, both age features are zero.

The extractor requires timezone-aware `now`, a finite non-negative numeric decay rate, and a `now` value that is not earlier than the memory's creation or last-access timestamp.

### Why normalize features?

The age transforms and access-frequency transform keep the feature values in `[0, 1]`. This gives the learner a bounded input range and makes the model weights easier to interpret relative to one another. It does not make the features statistically independent or guarantee that the model is calibrated.

### Feature scope

These are lifecycle features, not query-specific relevance features. The current model does not use the retrieval query, semantic similarity, task description, memory content embeddings, or an LLM-generated explanation. It learns a lifecycle priority signal from the four features listed above.

## 5. Adaptive model

`AdaptiveModel` contains:

- `weights`: one finite numeric weight for each expected feature;
- `bias`: the logistic-regression intercept;
- `sample_count`: number of learning updates represented by the model;
- `version`: model schema/version field, initially `1`;
- `updated_at`: timezone-aware timestamp.

The expected feature names are `creation_age`, `last_access_age`, `importance`, and `access_frequency`. The default weights are:

```python
{
    "creation_age": -0.4,
    "last_access_age": -0.6,
    "importance": 0.6,
    "access_frequency": 0.4,
}
```

These are baseline parameters, not empirically universal truths. They encode an initial tendency for older and less recently accessed memories to receive lower scores, and for higher-importance and more frequently accessed memories to receive higher scores. Learning can adjust these parameters.

`sample_count` is incremented by each successful call to `AdaptiveLearner.update`. The current learner preserves `version` when producing an updated model; it does not automatically increment the version on every update.

## 6. Online logistic regression

The learner predicts a usefulness score using the sigmoid function:

\[
\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}
\]

where

\[
z = b + \sum_i w_i x_i
\]

Here, `b` is the bias, `w_i` is a feature weight, and `x_i` is the corresponding normalized feature.

The prediction is in `[0, 1]` and can be interpreted as the model's estimated usefulness target. It is not guaranteed to be a calibrated probability.

### Gradient calculation

For usefulness target `y` and confidence `c`, the implementation calculates the error:

\[
e = \hat{y} - y
\]

For each feature, the weight gradient is:

\[
g_i = c e x_i + \lambda w_i
\]

The bias gradient is:

\[
g_b = c e
\]

where `\lambda` is the regularization coefficient. The regularization term discourages weights from growing without bound. It applies to feature weights, not to the bias.

### Gradient clipping and parameter update

The learner calculates the global gradient norm across all feature gradients and the bias gradient:

\[
\|g\|_2 = \sqrt{\sum_i g_i^2 + g_b^2}
\]

If this norm exceeds `max_gradient_norm`, all gradients are scaled by the same clipping factor. Parameters are then updated with gradient descent:

\[
w_i' = w_i - \eta g_i
\]

\[
b' = b - \eta g_b
\]

where `\eta` is the learning rate.

The returned model increments `sample_count` by one and sets `updated_at` to the current UTC time. The learner does not mutate the input model in place.

## 7. Learning configuration

`AdaptiveLearningConfig` is a frozen dataclass with these defaults:

| Parameter | Default | Constraint | Purpose |
| --- | ---: | --- | --- |
| `learning_rate` | `0.01` | finite and positive | Step size for gradient descent. |
| `regularization` | `0.001` | finite and non-negative | L2-style weight regularization. |
| `max_gradient_norm` | `1.0` | finite and positive | Upper bound for the global gradient norm. |
| `min_samples` | `5` | integer, at least 1 | Configuration field for minimum samples. |

`AdaptiveLearner` accepts an optional `AdaptiveLearningConfig`:

```python
from memory_on_steroids.adaptive.learner import (
    AdaptiveLearner,
    AdaptiveLearningConfig,
)

learner = AdaptiveLearner(
    AdaptiveLearningConfig(
        learning_rate=0.01,
        regularization=0.001,
        max_gradient_norm=1.0,
        min_samples=5,
    )
)
```

The learner's update path uses learning rate, regularization, and gradient clipping. `min_samples` is not used by `AdaptiveLearner.update`; the lifecycle strategy has its own `min_samples` parameter controlling when a learned model becomes active.

## 8. Learning coordinator

`AdaptiveLearningCoordinator` orchestrates one feedback update:

1. Validate the memory and feedback objects.
2. Confirm that the feedback memory UUID matches `memory.id`.
3. Emit `adaptive_learning.started` when an event emitter is configured.
4. Load the model for `agent_id` from the state store.
5. Create a default `AdaptiveModel` if no model exists.
6. Extract lifecycle features using `now` and `decay_rate`.
7. Apply `AdaptiveLearner.update`.
8. Emit `adaptive_learning.feedback_processed`.
9. Save the updated model for the agent.
10. Emit `adaptive_learning.completed` and return the updated model.

If an exception occurs inside the learning operation, the coordinator emits `adaptive_learning.failed` with the agent ID, memory ID, error type, and duration, then re-raises the exception.

The coordinator requires `agent_id`, `now`, and `decay_rate` as keyword-only arguments. The agent identifier must be non-empty in the state-store implementation. The feature extractor validates the timestamp and decay rate.

### Example

```python
from datetime import UTC, datetime
from uuid import UUID

from memory_on_steroids.adaptive.coordinator import AdaptiveLearningCoordinator
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.in_memory import InMemoryAdaptiveStateStore
from memory_on_steroids.models import AdaptiveFeedback, Memory
from memory_on_steroids.types import FeedbackSource, MemoryType

now = datetime.now(UTC)
memory = Memory(
    content="The user prefers concise technical explanations.",
    memory_type=MemoryType.SEMANTIC,
    importance=0.9,
)

coordinator = AdaptiveLearningCoordinator(
    learner=AdaptiveLearner(),
    feature_extractor=AdaptiveFeatureExtractor(),
    state_store=InMemoryAdaptiveStateStore(),
)

feedback = AdaptiveFeedback(
    memory_id=UUID(memory.id),
    usefulness=0.9,
    confidence=0.8,
    source=FeedbackSource.EXPLICIT_USER,
    created_at=now,
)

updated_model = coordinator.learn(
    memory,
    feedback,
    agent_id="assistant-agent",
    now=now,
    decay_rate=0.1,
)

print(updated_model.sample_count)
```

The example demonstrates the learning API. It does not add the memory to a `MemoryStore`; learning and memory-record storage are separate operations.

## 9. Adaptive state persistence

`AdaptiveStateStore` defines three operations:

```python
load(agent_id: str) -> AdaptiveModel | None
save(agent_id: str, model: AdaptiveModel) -> None
reset(agent_id: str) -> bool
```

State is scoped by `agent_id`. The same backend can therefore hold separate adaptive models for multiple agents.

### In-memory state

```python
from memory_on_steroids.adaptive.state.in_memory import InMemoryAdaptiveStateStore

state_store = InMemoryAdaptiveStateStore()
```

The in-memory backend deep-copies models on save and load. State is lost when the process exits.

### JSON state

```python
from memory_on_steroids.adaptive.state.json import JSONAdaptiveStateStore

state_store = JSONAdaptiveStateStore(".memory_on_steroids/adaptive_state.json")
```

The JSON backend stores a versioned document containing an `agents` mapping. It creates parent directories as needed and writes through a temporary file, flushes and synchronizes the file, then replaces the target. This reduces the risk of leaving a partially written target file during a normal write.

The implementation does not provide inter-process locking or a multi-writer transaction protocol. Concurrent writers can overwrite one another's changes. Use a storage arrangement with appropriate coordination if multiple processes may update the same file.

### SQLite state

```python
from memory_on_steroids.adaptive.state.sqlite import SQLiteAdaptiveStateStore

state_store = SQLiteAdaptiveStateStore(".memory_on_steroids/adaptive_state.sqlite3")
```

The SQLite backend creates an `adaptive_models` table and performs an upsert by `agent_id`. It opens a connection for each operation. The special `":memory:"` path is rejected; use `InMemoryAdaptiveStateStore` for process-local in-memory state.

### Resetting an agent model

All state stores implement `reset(agent_id)`. It returns `True` when a model was removed and `False` when no model existed for that agent.

Resetting adaptive state does not delete memory records. The state backends store model parameters only.

## 10. Adaptive lifecycle scoring

`AdaptiveStrategy` implements the lifecycle strategy interface. It loads the model for an agent and calculates a sigmoid score from the same four features used during learning.

The active-model rule is:

- If no model exists, use the baseline model.
- If the stored model has fewer than `min_samples` updates, use the baseline model.
- Otherwise, use the stored learned model.

The default `min_samples` is `5`. This is a warm-up threshold, not a guarantee of statistical quality.

The score is calculated as:

\[
score(memory) = \sigma\left(b + \sum_i w_i x_i(memory)\right)
\]

`AdaptiveStrategy` requires a non-empty `agent_id`. `LifecycleEngine` must be configured with an adaptive strategy when `MemoryConfig.decay_strategy` is `DecayStrategy.ADAPTIVE`. The lifecycle engine's adaptive scoring path also requires the caller to provide an agent ID.

A learned adaptive score is a lifecycle priority signal. It is not a query relevance score, a probability that a memory is true, or a direct measure of semantic similarity.

## 11. Wiring adaptive learning into lifecycle scoring

Learning and scoring must use compatible state-store and feature-extraction configurations. In particular, the coordinator must save model state to the same logical backend that the adaptive strategy reads from.

```python
from memory_on_steroids.adaptive.coordinator import AdaptiveLearningCoordinator
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.sqlite import SQLiteAdaptiveStateStore
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.types import DecayStrategy

state_store = SQLiteAdaptiveStateStore("adaptive_state.sqlite3")
feature_extractor = AdaptiveFeatureExtractor()

coordinator = AdaptiveLearningCoordinator(
    learner=AdaptiveLearner(),
    feature_extractor=feature_extractor,
    state_store=state_store,
)

adaptive_strategy = AdaptiveStrategy(
    state_store=state_store,
    feature_extractor=feature_extractor,
    min_samples=5,
)

lifecycle_engine = LifecycleEngine(
    config=MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE),
    adaptive_strategy=adaptive_strategy,
)
```

The `coordinator` is used by application code when valid feedback becomes available. The `lifecycle_engine` is used when lifecycle scores are needed, for example during retrieval. The snippet wires the components; it does not generate feedback or execute an agent loop.

## 12. Observability

When an `EventEmitter` is supplied to `AdaptiveLearningCoordinator`, it emits these event names:

| Event | Meaning |
| --- | --- |
| `adaptive_learning.started` | A learning operation has started. |
| `adaptive_learning.feedback_processed` | The learner produced an updated model, before persistence completes. |
| `adaptive_learning.completed` | The updated model was saved successfully. |
| `adaptive_learning.failed` | An exception occurred during the operation. |

Failure metadata includes `agent_id`, `memory_id`, `error_type`, and `duration_ms`. Completion metadata includes `agent_id`, `memory_id`, and `duration_ms`.

Events provide operational visibility. They do not constitute a durable audit log unless the application connects an observer that persists them.

## 13. Important boundaries and limitations

- **No automatic feedback collection:** the application must construct `AdaptiveFeedback` and call the coordinator.
- **No automatic memory persistence:** learning does not add, update, or delete memory records.
- **No built-in LLM evaluator:** usefulness labels must come from the integrating application.
- **Lifecycle-only features:** the model currently uses age, last-access age, importance, and access frequency. It does not learn query relevance or content semantics.
- **Agent-scoped state:** a model is loaded and saved by `agent_id`; applications should use stable, correctly isolated identifiers.
- **Warm-up fallback:** the baseline model is used until the stored model reaches the configured sample threshold.
- **No automatic model version migration:** state stores persist the current `AdaptiveModel` fields; the application should account for compatibility when changing model schemas.
- **Concurrency:** the JSON backend has no multi-writer coordination. The state-store interface does not itself promise distributed locking or atomic compare-and-swap updates.
- **No guarantee of improved outcomes:** online updates can improve or degrade scoring depending on feedback quality, distribution shifts, and configuration.

## 14. Practical guidance

1. Use feedback that is causally or operationally related to memory usefulness.
2. Keep agent identifiers stable and isolate models between agents that should not share learning.
3. Start with the default baseline and conservative learning settings; tune using evaluation data.
4. Monitor feedback distributions, model sample counts, and lifecycle score distributions.
5. Evaluate retrieval and lifecycle outcomes before and after enabling adaptive scoring.
6. Keep a way to reset or replace a model if feedback becomes noisy or the task changes materially.
7. Treat adaptive scores as one component of a larger memory policy, not as an autonomous truth or relevance judgment.

## 15. Related documentation

- [Architecture](ARCHITECTURE.md)
- [Cognitive architecture](COGNITIVE_ARCHITECTURE.md)
- [Memory lifecycle](MEMORY_LIFECYCLE.md)
- [Design decisions](DESIGN_DECISIONS.md)
- [Roadmap](ROADMAP.md)
