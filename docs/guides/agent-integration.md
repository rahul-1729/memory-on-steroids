# Integrating Memory on Steroids with an AI Agent

Memory on Steroids provides a memory-management layer that an agent application can call. It does not provide an agent executor, prompt orchestration, LLM client, tool-calling loop, or framework adapter.

The integration boundary is deliberately small: your agent decides what should become a memory, when to retrieve memories, how to use retrieved context, and whether an outcome is useful feedback. Memory on Steroids supplies memory records, storage interfaces, retrieval and ranking, lifecycle scoring, adaptive model learning, consolidation primitives, and observability extension points.

This guide starts with a framework-independent agent loop and then explains how the same responsibilities map to frameworks such as LangChain and Google ADK. Framework-specific examples are integration patterns, not built-in adapters shipped by the package.

## 1. Where the memory layer fits

A typical agent application has several responsibilities:

1. Receive a request from a user.
2. Identify the user or agent scope.
3. Retrieve relevant memories.
4. Build the model input using the request, retrieved context, and current application state.
5. Run the model and any tool calls.
6. Return the response.
7. Decide which new information should be stored.
8. Optionally record feedback or outcomes for adaptive learning.

Memory on Steroids fits between application state and the agent's reasoning process.

```mermaid
flowchart TD
    U[User request] --> A[Agent application]
    A --> Q[Build retrieval query]
    Q --> R[RetrievalEngine]
    R --> S[MemoryStore]
    S --> R
    R --> C[Relevant memories]
    C --> P[Build model context]
    P --> L[LLM and tool loop]
    L --> O[Agent response]
    O --> U
    L --> W[Memory write policy]
    W --> M[Create or update Memory]
    M --> S
    L --> F[Outcome or human feedback]
    F --> AL[AdaptiveLearningCoordinator]
    AL --> AS[AdaptiveStateStore]
```

The diagram shows a common integration pattern. The package does not automatically decide which user statements are important, construct prompts, invoke a model, or turn every conversation message into a memory.

## 2. Install and import the core components

Install the package:

```powershell
python -m pip install memory-on-steroids
```

The examples below use the in-memory record store and BM25 ranker. The in-memory store is suitable for learning and small prototypes. It does not persist records across process restarts.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType
```

The package's root module exposes the version, not every public class. Use the documented submodule imports shown in the examples.

## 3. Create the memory store and retrieval engine

Create one store and pass it to a retrieval engine.

```python
memory_store = InMemoryStore()

retrieval_engine = RetrievalEngine(
    store=memory_store,
    ranker=BM25Ranker(),
)
```

The store owns memory records. The retrieval engine asks the store for candidates, applies configured ranking strategies, and returns an ordered list.

The BM25 ranker is a lexical baseline. For semantic retrieval, implement an `EmbeddingProvider` and configure `SemanticRanker`. Memory on Steroids does not bundle a concrete embedding model or vector database.

## 4. Decide what the agent should remember

Memory selection is an application policy. Avoid treating every token or every conversation turn as a durable memory.

A useful policy distinguishes information by purpose:

| Memory type | Typical agent information | Example |
|---|---|---|
| `WORKING` | Temporary context needed during an active task | Current task constraints |
| `EPISODIC` | Events and interactions | A user asked for a comparison yesterday |
| `SEMANTIC` | Facts and stable knowledge | The user's project uses PostgreSQL |
| `PROCEDURAL` | Instructions and repeatable procedures | Always validate a generated report before delivery |

These are conceptual examples, not automatic classification rules. Your application must decide the appropriate type.

For example, a user statement such as “I prefer concise explanations” may be a candidate semantic preference if your product's policy permits storing it. A one-off request such as “make this answer shorter” may only apply to the current response.

### A simple memory-write helper

The following helper centralizes record creation and makes the application responsible for the memory type, importance, metadata, and source.

```python
from typing import Any

from memory_on_steroids.models import Memory
from memory_on_steroids.storage import MemoryStore
from memory_on_steroids.types import MemoryType


def remember(
    store: MemoryStore,
    *,
    content: str,
    memory_type: MemoryType,
    agent_id: str,
    importance: float = 0.5,
    metadata: dict[str, Any] | None = None,
    source: str = "agent",
) -> Memory:
    memory = Memory(
        content=content,
        memory_type=memory_type,
        importance=importance,
        metadata={
            **(metadata or {}),
            "agent_id": agent_id,
        },
        source=source,
    )
    store.add(memory)
    return memory
```

The `agent_id` metadata in this example is an application-level filter convention. The ordinary `MemoryStore` interface does not enforce tenant isolation or access control. Your application must enforce authorization before retrieval and writes.

Example writes:

```python
remember(
    memory_store,
    content="The user is preparing a technical comparison of two engineering colleges.",
    memory_type=MemoryType.EPISODIC,
    agent_id="user-123",
    importance=0.6,
    metadata={"topic": "college-comparison"},
)

remember(
    memory_store,
    content="The user prefers comparison tables with fees, placements, and branch-wise details.",
    memory_type=MemoryType.SEMANTIC,
    agent_id="user-123",
    importance=0.9,
    metadata={"topic": "response-preference"},
)
```

These are illustrative records. In a real application, only store information that is appropriate under your product's privacy, consent, and retention policies.

## 5. Retrieve memories before the model call

Before generating a response, retrieve memories using the current request as the query.

```python
def retrieve_context(
    retrieval: RetrievalEngine,
    *,
    user_id: str,
    query: str,
    limit: int = 5,
) -> list[Memory]:
    return retrieval.retrieve(
        query=query,
        metadata={"agent_id": user_id},
        limit=limit,
    )
```

Use the returned memories to build a context section for the model:

```python
memories = retrieve_context(
    retrieval_engine,
    user_id="user-123",
    query="Compare the colleges and include placement details.",
    limit=5,
)

memory_context = "\n".join(
    f"- {memory.content}"
    for memory in memories
)
```

Your model prompt or framework context might include:

```text
Relevant stored context:
- The user prefers comparison tables with fees, placements, and branch-wise details.

Current request:
Compare the colleges and include placement details.
```

The prompt is owned by your application. Memory on Steroids returns memory objects; it does not format prompts or decide how much retrieved context should be shown to the model.

### Filtering and pagination

`RetrievalEngine.retrieve` supports structured filters including:

- `memory_type`
- `source`
- `metadata`
- `created_after`
- `created_before`
- `offset`
- `limit`

For example:

```python
episodic_memories = retrieval_engine.retrieve(
    query="college comparison",
    memory_type=MemoryType.EPISODIC,
    metadata={"agent_id": "user-123"},
    limit=10,
)
```

The current `InMemoryStore.search` applies the structured filters, not the query text or pagination. The retrieval engine applies ranking and then pagination. See the storage and retrieval guides for the exact responsibilities of each layer.

## 6. Record successful memory access

A returned memory is a record object. With `InMemoryStore`, reads return defensive copies. Calling `record_access()` on a retrieved object does not update the stored record until you call `store.update()`.

```python
for memory in memories:
    memory.record_access()
    memory_store.update(memory)
```

This records access count and last-accessed time. `record_access()` does not refresh `updated_at`.

For a custom store, follow the same `MemoryStore` contract and document whether it returns copies or live objects. The built-in in-memory store uses deep copies for `get`, `list`, and `search`.

Do not mark a memory as accessed merely because it was fetched if your application defines access as actually using it. For example, an agent may retrieve ten candidates but include only two in the final model context. Your access policy should reflect what “access” means in your application.

## 7. Store new information after the agent responds

After the model or tool loop completes, the application can decide whether the interaction contains durable information.

For example:

```python
def after_response(
    store: InMemoryStore,
    *,
    user_id: str,
    user_message: str,
    assistant_response: str,
) -> None:
    # This example stores a compact interaction summary as an episode.
    # A production application should use an explicit extraction policy.
    summary = (
        f"User request: {user_message}\n"
        f"Agent response summary: {assistant_response}"
    )

    remember(
        store,
        content=summary,
        memory_type=MemoryType.EPISODIC,
        agent_id=user_id,
        importance=0.4,
        metadata={"kind": "interaction-summary"},
        source="conversation",
    )
```

This example demonstrates the write path, not a recommended policy to persist every interaction verbatim. Production systems should consider:

- Whether the information is useful beyond the current turn.
- Whether the information is sensitive or identifying.
- Whether the user has consented to the relevant form of retention.
- Whether an existing memory should be updated instead of creating a duplicate.
- Whether the memory should expire or be excluded from long-term storage.
- Whether the content is an observed fact, an inference, or an unverified claim.

The `Memory` model supports `content`, `memory_type`, `importance`, `metadata`, `source`, and optional `decay_rate`, among other fields. The package does not provide an LLM-based memory extraction pipeline.

## 8. A compact framework-independent agent loop

The following example puts retrieval, context construction, a model call placeholder, and memory writing together. Replace `generate_with_your_model` with your own LLM client or agent executor.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


store = InMemoryStore()

retrieval = RetrievalEngine(
    store=store,
    ranker=BM25Ranker(),
)


def remember_episode(user_id: str, content: str) -> None:
    store.add(
        Memory(
            content=content,
            memory_type=MemoryType.EPISODIC,
            importance=0.5,
            metadata={"agent_id": user_id},
            source="conversation",
        )
    )


def build_memory_context(user_id: str, query: str) -> str:
    results = retrieval.retrieve(
        query=query,
        metadata={"agent_id": user_id},
        limit=5,
    )

    return "\n".join(f"- {item.content}" for item in results)


def generate_with_your_model(
    *,
    user_message: str,
    memory_context: str,
) -> str:
    # Replace this function with your model call.
    # Pass memory_context as a clearly labelled context section.
    raise NotImplementedError("Connect your LLM or agent executor here")


def agent_turn(user_id: str, user_message: str) -> str:
    memory_context = build_memory_context(user_id, user_message)

    response = generate_with_your_model(
        user_message=user_message,
        memory_context=memory_context,
    )

    # This is a deliberately simple write policy.
    # Replace it with extraction, filtering, and retention rules.
    remember_episode(
        user_id,
        f"User asked: {user_message}\nAgent response: {response}",
    )

    return response
```

The function is a skeleton because the package intentionally does not select or call an LLM. The `NotImplementedError` marks the integration point that belongs to your application.

## 9. Adaptive learning from outcomes

Adaptive learning is optional. It is useful when your application can collect meaningful feedback about whether retrieved memories were useful.

The package separates adaptive model learning from memory-record storage:

- `MemoryStore` stores memory records.
- `AdaptiveStateStore` stores adaptive model state.
- `AdaptiveLearningCoordinator` applies feedback to an adaptive model and persists the updated model.
- `AdaptiveFeedback` describes a feedback observation.

The adaptive model state is not the same thing as the memory records. Saving an adaptive model to JSON or SQLite does not persist the ordinary memories in `InMemoryStore`.

### Feedback model

`AdaptiveFeedback` requires:

- `memory_id`: a UUID, not a string.
- `usefulness`: numeric value from `0.0` to `1.0`.
- `confidence`: numeric value from `0.0` to `1.0`.
- `source`: a `FeedbackSource` enum member.
- `created_at`: timezone-aware datetime.
- Optional `retrieval_id`: UUID.

The feedback source enum includes:

```python
from memory_on_steroids.types import FeedbackSource

FeedbackSource.EXPLICIT_USER
FeedbackSource.HUMAN_EVALUATION
FeedbackSource.AGENT_OUTCOME
FeedbackSource.TASK_OUTCOME
```

Do not treat mere retrieval or exposure as proof that a memory was useful. Feedback should represent an actual signal, such as an explicit user rating, human evaluation, or task outcome.

### Coordinator integration

A typical setup uses an adaptive learner, feature extractor, and adaptive state store:

```python
from memory_on_steroids.adaptive.coordinator import AdaptiveLearningCoordinator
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

When your application has genuine feedback for a memory, it can submit it:

```python
from datetime import UTC, datetime
from uuid import UUID

from memory_on_steroids.models import AdaptiveFeedback
from memory_on_steroids.types import FeedbackSource

memory = memory_store.get(memory_id)
if memory is None:
    raise LookupError("Memory does not exist")

feedback = AdaptiveFeedback(
    memory_id=UUID(memory.id),
    usefulness=0.9,
    confidence=0.8,
    source=FeedbackSource.EXPLICIT_USER,
    created_at=datetime.now(UTC),
)

updated_model = coordinator.learn(
    memory,
    feedback,
    agent_id="user-123",
    now=datetime.now(UTC),
    decay_rate=0.1,
)
```

The example assumes that `memory.id` is a UUID-formatted string, which is the format generated by the default `Memory` ID factory. If an application supplies custom IDs, it must ensure they can be converted to UUIDs before constructing `AdaptiveFeedback`.

The `agent_id` scopes the adaptive model state. Use a stable identifier that represents the agent or user scope your application intends to learn for. Do not use an untrusted request parameter as an authorization check.

The `decay_rate` argument is passed to feature extraction. Choose it consistently with your lifecycle policy. The coordinator does not automatically infer a feedback usefulness score from the agent response.

### Choosing an adaptive state backend

The package includes:

- `InMemoryAdaptiveStateStore`
- `JSONAdaptiveStateStore`
- `SQLiteAdaptiveStateStore`

These persist adaptive model state, not memory records. The in-memory backend is temporary. JSON and SQLite provide local persistence options. Review their operational characteristics before using them in a multi-process or multi-instance deployment.

## 10. Lifecycle scoring and retrieval

Lifecycle scoring is separate from query relevance. Relevance estimates whether a memory matches the current query. Lifecycle scoring estimates a memory's lifecycle value under the configured policy.

`RetrievalEngine` can combine configured rankers with a lifecycle ranking using rank fusion.

```python
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.types import DecayStrategy

lifecycle = LifecycleEngine(
    config=MemoryConfig(
        decay_strategy=DecayStrategy.HYBRID,
        default_decay_rate=0.1,
        enable_decay=True,
    )
)

retrieval = RetrievalEngine(
    store=memory_store,
    ranker=BM25Ranker(),
    lifecycle_engine=lifecycle,
    ranking_weights=[1.0, 0.5],
)
```

When a lifecycle engine is configured, its ranking is an additional ranking source. In this example, the first weight belongs to BM25 and the second to lifecycle ranking.

Semantic and procedural memories are treated as persistent by default when their individual `decay_rate` is `None`. A per-memory decay rate overrides the configured default. Setting `enable_decay=False` makes lifecycle scores equal to `1.0`.

If adaptive lifecycle scoring is selected, inject an `AdaptiveStrategy` backed by an `AdaptiveStateStore`. Adaptive lifecycle scoring requires an `agent_id` during retrieval. See [Memory lifecycle](../MEMORY_LIFECYCLE.md) and [Adaptive learning](../ADAPTIVE_LEARNING.md) for setup and constraints.

## 11. Consolidating related memories

Consolidation is an optional maintenance workflow, not an automatic side effect of retrieval or memory creation.

The consolidation components separate:

1. Candidate selection.
2. Grouping related memories.
3. Generating a consolidated representation through a `ConsolidationProvider`.
4. Applying the resulting `ConsolidationResult` to the memory store.

The package does not include an LLM consolidation provider. Your application must supply the provider and any similarity implementation required by the chosen grouping strategy.

`ConsolidationEngine.consolidate()` produces a batch result. `ConsolidationApplier.apply()` persists a validated consolidation result as a semantic memory and records source-memory provenance. The applier does not delete the original memories.

Because consolidation may create derived facts, the application should retain provenance and have a policy for correcting or invalidating derived memories when their source records change.

See [Consolidation](../core/consolidation.md) for the component contracts and workflow.

## 12. Mapping the integration to agent frameworks

The package is framework-agnostic. The same integration responsibilities apply regardless of whether the agent is built with LangChain, Google ADK, or a custom loop.

### LangChain-style integration

A LangChain application can call `RetrievalEngine.retrieve()` before invoking its chain or agent, then pass the returned memory content into the chain's context variables.

Conceptually:

```python
def invoke_application_agent(user_id: str, user_input: str):
    memories = retrieval_engine.retrieve(
        query=user_input,
        metadata={"agent_id": user_id},
        limit=5,
    )

    context = "\n".join(memory.content for memory in memories)

    return your_langchain_chain.invoke(
        {
            "input": user_input,
            "memory_context": context,
        }
    )
```

This is ordinary Python orchestration around a LangChain chain. It is not a `memory-on-steroids` LangChain adapter, and it does not use LangChain's built-in memory abstractions.

### Google ADK-style integration

A Google ADK application can place retrieval in an agent callback, tool, or application service that runs before the model is asked to respond. The service can return a context string or structured memory objects for the agent's instruction/context-building step.

Conceptually:

```python
def get_agent_memory_context(user_id: str, user_input: str) -> str:
    memories = retrieval_engine.retrieve(
        query=user_input,
        metadata={"agent_id": user_id},
        limit=5,
    )

    return "\n".join(f"- {memory.content}" for memory in memories)
```

Call this function from the ADK integration point appropriate to your agent's execution design. The exact callback or tool registration depends on the ADK version and application architecture. No Google ADK dependency or adapter is included in this package.

### Custom agent loop

For a custom loop, call retrieval before model generation, then call the store's write/update methods after the turn. This is the most direct integration and is demonstrated earlier in this guide.

## 13. Multi-user and multi-agent isolation

The core package does not provide a tenant or authorization system. Adding an `agent_id` field to metadata is not sufficient by itself to make a shared store secure.

For a multi-user application:

- Authenticate the caller before any memory operation.
- Derive the user or agent scope from trusted server-side identity, not arbitrary request data.
- Apply scope filters to every retrieval query.
- Validate ownership before `get`, `update`, or `delete`.
- Prevent callers from supplying another user's metadata filter.
- Consider separate stores or database-level tenant constraints for stronger isolation.
- Apply authorization to consolidation and maintenance jobs as well as interactive retrieval.
- Keep adaptive model state scoped using stable agent IDs.
- Test cross-tenant access explicitly.

A custom persistent `MemoryStore` can enforce tenant isolation at the database layer. The built-in `InMemoryStore` is a simple dictionary-backed implementation and does not implement tenant-aware authorization.

## 14. Persistence and deployment boundaries

The default `InMemoryStore` loses memory records when the process exits. It is not a production persistence solution by itself.

For a production deployment, implement a persistent `MemoryStore` or use an external storage service behind that interface. The custom storage guide describes the contract and a PostgreSQL example.

Keep these persistence concerns distinct:

| Data | Interface or component | Built-in options |
|---|---|---|
| Ordinary memory records | `MemoryStore` | `InMemoryStore` |
| Adaptive model state | `AdaptiveStateStore` | In-memory, JSON, SQLite |
| Embedding vectors | Your `EmbeddingProvider` or external index | No bundled vector database |
| LLM conversation state | Your agent framework/application | Not managed by this package |
| Tool execution state | Your agent framework/application | Not managed by this package |

For horizontally scaled agents, ensure all instances use compatible persistent stores and consistent configuration. Consider concurrency, transaction boundaries, backups, schema migrations, and recovery procedures.

## 15. Observability and error handling

The package provides an `EventEmitter` extension point. Components such as retrieval, lifecycle scoring, consolidation, and adaptive learning can emit `ObservabilityEvent` objects when an emitter is supplied.

Your application can register an observer to forward events to its logging or monitoring system.

```python
from memory_on_steroids.observability.base import EventObserver
from memory_on_steroids.observability.emitter import EventEmitter


class LoggingObserver(EventObserver):
    def on_event(self, event):
        print(
            event.name,
            event.component,
            event.metadata,
        )


event_emitter = EventEmitter()
event_emitter.register(LoggingObserver())

retrieval = RetrievalEngine(
    store=memory_store,
    ranker=BM25Ranker(),
    event_emitter=event_emitter,
)
```

Use the exact observer method signature from the installed version when implementing your observer. The observer contract is defined in `observability/base.py`, and the event fields are defined in `observability/models.py`.

The emitter catches and logs observer exceptions so an observer failure does not normally interrupt the component emitting the event. Your application should still monitor observer failures and avoid putting secrets or raw private memory content into event metadata.

At the application boundary, define behaviour for:

- Storage unavailable or write failure.
- Retrieval failure or timeout from an external ranker/provider.
- Empty retrieval results.
- Adaptive feedback validation or persistence failure.
- Model-provider failure after memory retrieval.
- Partial success, such as a successful model response followed by a failed memory write.

Memory should usually be an auxiliary capability, not a single point of failure for the entire agent. Whether the agent can continue without memory is a product decision. Make that fallback explicit and observable.

## 16. Privacy, retention, and security

Memory systems can accumulate personal information and sensitive operational context. Treat memory storage as a data-governance boundary.

Recommended controls include:

- Minimize what is stored.
- Avoid storing secrets, credentials, access tokens, and unnecessary sensitive data.
- Define user-visible retention and deletion policies.
- Enforce access control on reads, writes, updates, and deletes.
- Encrypt persistent storage and backups where appropriate.
- Protect logs and observability events from leaking memory content.
- Review whether external embedding or LLM providers receive memory content.
- Preserve provenance for derived memories.
- Test deletion across source memories, derived memories, and adaptive state where applicable.

The library provides data structures and extension points. It does not implement a complete consent, access-control, encryption, retention, or unlearning system.

## 17. Integration checklist

Before shipping an agent integration, verify the following:

- [ ] The application has an explicit memory-write policy.
- [ ] Memory types are assigned intentionally.
- [ ] Retrieval is scoped to the authenticated user or agent.
- [ ] Retrieved context is bounded before it is sent to the model.
- [ ] The agent can handle an empty retrieval result.
- [ ] Memory access is recorded according to a defined policy.
- [ ] Updates are written back through `MemoryStore.update()`.
- [ ] Adaptive learning receives real feedback, not mere exposure.
- [ ] Adaptive state uses a stable and correctly scoped `agent_id`.
- [ ] Persistence is suitable for the deployment topology.
- [ ] Consolidation retains provenance and does not silently delete source memories.
- [ ] Errors and latency are observable.
- [ ] Privacy, retention, and deletion requirements are tested.

## 18. Relevant source files

The main implementation points are:

- `src/memory_on_steroids/models/memory.py`
- `src/memory_on_steroids/models/query.py`
- `src/memory_on_steroids/storage/base.py`
- `src/memory_on_steroids/storage/in_memory.py`
- `src/memory_on_steroids/retrieval/engine.py`
- `src/memory_on_steroids/retrieval/base.py`
- `src/memory_on_steroids/lifecycle/engine.py`
- `src/memory_on_steroids/adaptive/coordinator.py`
- `src/memory_on_steroids/adaptive/state/base.py`
- `src/memory_on_steroids/consolidation/engine.py`
- `src/memory_on_steroids/consolidation/applier.py`
- `src/memory_on_steroids/observability/emitter.py`

Related documentation:

- [Introduction](../concepts/introduction.md)
- [Memory types](../concepts/memory-types.md)
- [Memory lifecycle](../MEMORY_LIFECYCLE.md)
- [Adaptive learning](../ADAPTIVE_LEARNING.md)
- [Retrieval](../core/retrieval.md)
- [Storage](../core/storage.md)
- [Consolidation](../core/consolidation.md)
- [Custom storage backend](custom-storage-backend.md)
- [Custom ranker](custom-ranker.md)
