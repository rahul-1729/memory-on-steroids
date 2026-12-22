<p align="center">
  <img src="assets/banner.png" alt="memory-on-steroids" width="700">
</p>

<p align="center">
  <a href="https://pypi.org/project/memory-on-steroids/"><img src="https://img.shields.io/pypi/v/memory-on-steroids" alt="PyPI"></a>
  <a href="https://pypi.org/project/memory-on-steroids/"><img src="https://img.shields.io/pypi/pyversions/memory-on-steroids" alt="Python"></a>
  <a href="https://github.com/rahul-1729/memory-on-steroids/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
</p>

<p align="center">
  A modular, framework-agnostic memory management library for AI agents.
</p>

---

## What is this?

Memory on Steroids provides a structured approach to storing, managing, and retrieving memories in agentic systems. Inspired by the [CoALA](https://arxiv.org/abs/2309.02427) cognitive architecture, it implements four memory types — **working**, **episodic**, **semantic**, and **procedural** — so your agents can retain knowledge, recall experiences, manage context, and learn from interactions.

It is **framework-agnostic**: no dependency on LangChain, LlamaIndex, or any particular LLM provider.

## Features

- **Four memory types** — Working, Episodic, Semantic, and Procedural
- **Pluggable storage** — In-memory backend included; bring your own by implementing the `MemoryStore` interface
- **Structured retrieval** — Filter by type, source, metadata, and time range
- **Rank fusion** — Combine relevance and lifecycle rankings via Reciprocal Rank Fusion
- **Lifecycle management** — Exponential and hybrid decay strategies with configurable rates
- **Adaptive learning** — Online logistic-regression model that learns memory priority from feedback, with cold-start handling
- **Persistent adaptive state** — Save and restore adaptive models with JSON or SQLite backends
- **Zero dependencies** — Pure Python, nothing outside the standard library

## Installation

```bash
pip install memory-on-steroids
```

> Requires **Python 3.12+**

## Quick Start

### Store and retrieve memories

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.storage.in_memory import InMemoryStore
from memory_on_steroids.types import MemoryType

store = InMemoryStore()

# Create and store a memory
memory = Memory(
    content="The user prefers dark mode.",
    memory_type=MemoryType.SEMANTIC,
    importance=0.8,
    source="settings",
)
store.add(memory)

# Retrieve it
retrieved = store.get(memory.id)
print(retrieved.content)
```

### Search with filters

```python
from memory_on_steroids.models import MemoryQuery

query = MemoryQuery(
    memory_type=MemoryType.EPISODIC,
    source="conversation",
)
results = store.search(query)
```

### Retrieval with lifecycle scoring

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.types import DecayStrategy

config = MemoryConfig(
    decay_strategy=DecayStrategy.HYBRID,
    default_decay_rate=0.1,
)
lifecycle = LifecycleEngine(config)
engine = RetrievalEngine(store, lifecycle_engine=lifecycle)

# Memories are ranked by lifecycle freshness
top_memories = engine.retrieve(
    memory_type=MemoryType.EPISODIC,
    limit=5,
)
```

### Adaptive learning from feedback

```python
from memory_on_steroids.adaptive.coordinator import AdaptiveLearningCoordinator
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import AdaptiveLearner
from memory_on_steroids.adaptive.state.json import JsonAdaptiveStateStore
from memory_on_steroids.models import AdaptiveFeedback
from memory_on_steroids.types.feedback_source import FeedbackSource
from datetime import datetime, UTC

coordinator = AdaptiveLearningCoordinator(
    learner=AdaptiveLearner(),
    feature_extractor=AdaptiveFeatureExtractor(),
    state_store=JsonAdaptiveStateStore("adaptive_state.json"),
)

feedback = AdaptiveFeedback(
    memory_id=memory.id,
    relevance_score=0.9,
    source=FeedbackSource.EXPLICIT_USER,
)

updated_model = coordinator.learn(
    memory,
    feedback,
    agent_id="agent-1",
    now=datetime.now(UTC),
    decay_rate=0.1,
)
```

## Architecture

```
memory-on-steroids/
├── models/          # Memory, MemoryQuery, AdaptiveModel, AdaptiveFeedback
├── types/           # MemoryType, DecayStrategy, FeedbackSource enums
├── storage/         # MemoryStore interface + InMemoryStore
├── retrieval/       # RetrievalEngine, RankFusion, MemoryRanker interface
├── lifecycle/       # LifecycleEngine, decay strategies (exponential, hybrid)
├── adaptive/        # AdaptiveStrategy, AdaptiveLearner, AdaptiveLearningCoordinator
│   └── state/       # State persistence (in-memory, JSON, SQLite)
└── config.py        # MemoryConfig
```

## Project Status

Early development. The core API is functional and published on PyPI. APIs may evolve between releases.

## Contributing

Contributions are welcome. Please open an issue or submit a pull request on [GitHub](https://github.com/rahul-1729/memory-on-steroids).

## License

MIT
