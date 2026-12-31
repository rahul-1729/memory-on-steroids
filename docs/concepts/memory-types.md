# Memory Types in Memory on Steroids

Memory on Steroids defines four memory types:

- `WORKING`
- `EPISODIC`
- `SEMANTIC`
- `PROCEDURAL`

The categories are inspired by **CoALA: Cognitive Architectures for Language Agents**. They describe the role and nature of information retained by an agent. They are not simply labels for different database tables.

This guide explains the conceptual distinctions, gives practical examples, and describes how the current package represents and handles each type.

A key distinction throughout this guide is the difference between:

- **Conceptual guidance:** how a memory category is generally understood in cognitive architectures and agent design.
- **Implemented behaviour:** what the current Memory on Steroids source code actually does.

The package defines the four categories, but it does not automatically classify memories or enforce a complete cognitive architecture.

## 1. Why classify memories?

An agent may retain many kinds of information:

- What it is doing right now.
- What happened during a previous interaction.
- What it knows about a user or project.
- How to perform a recurring task.

These kinds of information have different purposes. Treating all of them identically can create problems.

For example:

- Temporary task state may not need to remain available after the task finishes.
- An important past event may remain useful even when it is old.
- A verified fact may remain valid until new evidence changes it.
- A procedure may need to be updated when the environment or tool changes.

A memory type gives the application a way to express the intended role of a record. It can then apply different extraction, retrieval, lifecycle, and consolidation policies.

The type alone does not guarantee that the policy is applied. The application and the configured components determine the actual behaviour.

## 2. The four categories at a glance

| Type | Core question | Information represented | Typical example |
|---|---|---|---|
| `WORKING` | What is needed for the current task? | Active task context and intermediate state | Current task constraints |
| `EPISODIC` | What happened? | Particular events and experiences | A previous deployment failure |
| `SEMANTIC` | What is known? | Facts, concepts, and generalized knowledge | A confirmed database choice |
| `PROCEDURAL` | How is it done? | Instructions, methods, and repeatable skills | A validated deployment checklist |

These categories are useful distinctions, not a mandatory pipeline. An application may use all four, or only the categories that fit its requirements.

## 3. Working memory

Working memory contains information that the agent needs while carrying out an active task.

Examples include:

- The current task objective.
- Constraints supplied by the user.
- Intermediate observations from tools.
- A temporary plan.
- Retrieved information selected for the current model context.
- Pending actions or unresolved subtasks.

### Example

Suppose an agent is helping a user prepare a technical report. During the task, it needs to retain:

- The report must compare three products.
- The output must be a Markdown document.
- The deadline is Friday.
- The pricing data still needs verification.

These details are active task context. They can be represented as working memories while the task is in progress.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType

working_memory = Memory(
    content=(
        "Current task: prepare a Markdown comparison of three products. "
        "Pricing data still needs verification."
    ),
    memory_type=MemoryType.WORKING,
    importance=0.8,
    source="active-task",
    metadata={
        "task_id": "report-001",
        "status": "in-progress",
    },
)
```

The identifiers and metadata keys in this example are application-defined.

### Typical characteristics

Working memory is generally:

- Task-dependent.
- Frequently updated.
- Relevant to the current execution context.
- Potentially short-lived.
- Closely associated with the agent's active plan or state.

### Lifecycle considerations

An application may clear, archive, or expire working memory when a task completes. However, `MemoryType.WORKING` does not automatically trigger task-end cleanup in the current package.

The current `LifecycleEngine` does not include a special working-memory cleanup mechanism. Working memories are not in its persistent-type set, so they follow the configured lifecycle strategy unless an individual memory has another decay-rate setting.

If working-memory cleanup is important, implement it as an explicit application policy or a separate maintenance workflow.

### Common mistake

Do not use working memory as a permanent transcript of everything the agent has seen. Keep active task state focused on information needed to complete the current task.

## 4. Episodic memory

Episodic memory represents particular events and experiences.

It can preserve useful information about what happened, the context in which it happened, and the observed outcome.

Examples include:

- A previous user interaction.
- A tool call and its result.
- A task the agent completed.
- A failed execution and the observed error.
- A decision made during a planning session.
- Feedback received after an agent response.

### Example

Suppose an agent attempts a deployment and the operation fails because an environment variable is missing.

```python
episodic_memory = Memory(
    content=(
        "The staging deployment failed because the DATABASE_URL "
        "environment variable was not configured."
    ),
    memory_type=MemoryType.EPISODIC,
    importance=0.7,
    source="deployment-agent",
    metadata={
        "environment": "staging",
        "event": "deployment-failure",
        "task_id": "deploy-204",
    },
)
```

This record describes an event. It does not, by itself, establish a universal rule about all deployments.

### Typical characteristics

Episodic memories are generally:

- Experience-oriented.
- Connected to a particular event or interaction.
- Context-dependent.
- Potentially useful for recalling similar situations.
- Often time-sensitive, but not automatically unimportant as they age.

### Lifecycle considerations

Recency can matter for episodic retrieval. A recent event may be more relevant to the current task than an older event. But age alone does not determine whether an experience remains useful.

For example, a deployment failure from six months ago may still be important if the same configuration problem remains unresolved.

In the current implementation, episodic memories are not included in `LifecycleEngine.PERSISTENT_TYPES`. When decay is enabled and no per-memory `decay_rate` is provided, they are scored using the configured default decay rate and strategy.

This is a lifecycle-scoring policy. It does not mean the package automatically deletes episodic memories when their score becomes low.

### Common mistake

Do not turn every event into a generalized fact. An event can be evidence for a broader lesson, but the generalization should be justified and should preserve its provenance where possible.

## 5. Semantic memory

Semantic memory represents facts, concepts, and generalized knowledge that can be used beyond the specific experience from which the information may have originated.

Examples include:

- A confirmed fact about a project.
- A known relationship between two concepts.
- A programming or domain concept.
- A stable user preference, when appropriately established.
- A general lesson supported by multiple observations.
- A verified system configuration.

### Example

After checking the project's configuration, an agent establishes that PostgreSQL is the primary database.

```python
semantic_memory = Memory(
    content="The project uses PostgreSQL as its primary database.",
    memory_type=MemoryType.SEMANTIC,
    importance=0.9,
    source="verified-project-configuration",
    metadata={
        "project": "agent-platform",
        "fact_status": "verified",
    },
)
```

The source and metadata values are application-defined. They can help an application distinguish verified facts from extracted or inferred information.

### Typical characteristics

Semantic memories are generally:

- Generalized and reusable.
- Less tied to one particular event.
- Useful across multiple tasks.
- Relatively stable, but not necessarily immutable.
- Subject to correction when reliable new evidence becomes available.

### Lifecycle considerations

A stable fact should not lose priority simply because time has passed. However, semantic memories can become outdated. A software version, project configuration, or user's preference may change.

In the current implementation, semantic memories are treated as persistent by default when `memory.decay_rate` is `None`. In `LifecycleEngine`, this means the lifecycle score is `1.0`, provided decay is enabled. If an individual semantic memory has a non-`None` decay rate, it is not protected by this default persistent-type rule and is scored using the selected strategy.

This behaviour is not a guarantee that the fact remains true. Persistence and validity are different concepts. The application still needs mechanisms to verify, update, supersede, or delete outdated facts.

### Common mistake

Do not treat a semantic memory as permanently true. Semantic memory should represent the system's current knowledge, including the evidence and confidence appropriate to the application.

## 6. Procedural memory

Procedural memory represents how to perform a task. It can contain instructions, methods, skills, or repeatable workflows.

Examples include:

- A validated deployment procedure.
- A debugging method.
- Steps for generating and validating a report.
- A reusable tool-use strategy.
- A support workflow with known preconditions.

### Example

An agent has a validated procedure for preparing a release:

```python
procedural_memory = Memory(
    content=(
        "Before creating a release: run the test suite, run Ruff, "
        "build the package, and verify the generated artifacts."
    ),
    memory_type=MemoryType.PROCEDURAL,
    importance=0.95,
    source="validated-release-workflow",
    metadata={
        "workflow": "python-package-release",
        "status": "validated",
    },
)
```

This memory describes a procedure rather than a single release event.

### Typical characteristics

Procedural memories are generally:

- Action-oriented.
- Reusable across tasks.
- Dependent on preconditions and environment.
- Updated when tools, systems, or validated practices change.

A procedure should include relevant context. A command sequence that works on one operating system or project may not work in another environment.

### Lifecycle considerations

A validated procedure may remain useful for a long time. It should not decay merely because it is old. However, it can become invalid when its dependencies or operating environment change.

In the current implementation, procedural memories are treated as persistent by default when `memory.decay_rate` is `None`. As with semantic memory, an explicit per-memory decay rate overrides that default persistent-type behaviour.

Persistence does not perform procedure validation. The application must decide when a procedure needs review or revalidation.

### Common mistake

Do not treat every observed action sequence as a reliable procedure. A procedure should be supported by evidence that the steps work under the stated conditions.

## 7. Distinguishing similar memories

Some information can be represented in more than one way depending on its role.

Consider the deployment example:

| Content | Memory type | Reason |
|---|---|---|
| “The current deployment task is targeting staging.” | Working | Active task context |
| “Yesterday's staging deployment failed because DATABASE_URL was missing.” | Episodic | A particular event |
| “The staging environment requires DATABASE_URL to connect to the database.” | Semantic | A generalized configuration fact |
| “Before deploying to staging, verify that DATABASE_URL is configured.” | Procedural | An instruction for future action |

The subject is similar, but the information serves different purposes.

### A practical classification test

Ask these questions in order:

1. **Is it needed mainly to manage the current task?** Consider `WORKING`.
2. **Does it describe a specific event or experience?** Consider `EPISODIC`.
3. **Does it state a fact or generalized understanding?** Consider `SEMANTIC`.
4. **Does it explain how to perform an action?** Consider `PROCEDURAL`.

If a record contains multiple kinds of information, consider splitting it into separate memories. For example, store the deployment failure as an episode and a validated pre-deployment check as a procedure.

Do not split records mechanically when the context would be lost. Preserve relationships through metadata or provenance where appropriate.

## 8. How the types relate to CoALA

Memory on Steroids takes inspiration from the four broad memory categories described in CoALA: Cognitive Architectures for Language Agents.

At a high level:

- Working memory supports the agent's current context and active reasoning.
- Episodic memory supports recall of particular experiences.
- Semantic memory supports reusable knowledge and facts.
- Procedural memory supports methods and skills for action.

CoALA is a conceptual cognitive architecture. It discusses memory in the broader context of language-agent decision-making and action. Memory on Steroids implements selected memory-management concepts; it does not claim to implement CoALA in full.

In particular, the existence of four `MemoryType` values does not mean the package provides a complete working-memory controller, episodic event system, knowledge graph, or procedural skill executor.

For the project's broader conceptual framing, see [Cognitive Architecture](../COGNITIVE_ARCHITECTURE.md) and [CoALA architecture](coala-architecture.md).

## 9. How MemoryType is implemented

The package defines `MemoryType` as a string enum:

```python
from memory_on_steroids.types import MemoryType

MemoryType.WORKING
MemoryType.EPISODIC
MemoryType.SEMANTIC
MemoryType.PROCEDURAL
```

The underlying string values are:

| Enum member | Value |
|---|---|
| `MemoryType.WORKING` | `"working"` |
| `MemoryType.EPISODIC` | `"episodic"` |
| `MemoryType.SEMANTIC` | `"semantic"` |
| `MemoryType.PROCEDURAL` | `"procedural"` |

A `Memory` requires a `MemoryType` value:

```python
memory = Memory(
    content="The user prefers concise technical explanations.",
    memory_type=MemoryType.SEMANTIC,
)
```

Passing an arbitrary string instead of a `MemoryType` member fails validation in `Memory.__post_init__`.

The enum classifies the record. It does not automatically change the content, infer importance, create embeddings, or select a retrieval strategy.

## 10. Current lifecycle behaviour by memory type

The current `LifecycleEngine` defines semantic and procedural memory as persistent types.

When decay is enabled:

| Memory type | `decay_rate=None` | Explicit `decay_rate` |
|---|---|---|
| Working | Uses configured lifecycle strategy and default decay rate | Uses configured strategy and the memory's rate |
| Episodic | Uses configured lifecycle strategy and default decay rate | Uses configured strategy and the memory's rate |
| Semantic | Returns lifecycle score `1.0` | Uses configured lifecycle strategy and the memory's rate |
| Procedural | Returns lifecycle score `1.0` | Uses configured lifecycle strategy and the memory's rate |

Additional details:

- `MemoryConfig.enable_decay=False` makes lifecycle scores `1.0` for all memory types.
- `MemoryConfig.default_decay_rate` is used when a memory has no explicit decay rate and is not covered by the persistent-type default.
- An explicit per-memory `decay_rate` overrides the default persistent-type behaviour for semantic and procedural memories.
- A low lifecycle score does not automatically delete a record.
- Lifecycle scoring is separate from query relevance ranking.

This is the behaviour of the current implementation, not a universal rule about how cognitive memory must work.

See [Memory lifecycle](../MEMORY_LIFECYCLE.md) for strategy details and configuration.

## 11. Retrieval implications

Memory type can be used as a retrieval filter:

```python
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.types import MemoryType

episodic_results = retrieval_engine.retrieve(
    query="previous deployment failure",
    memory_type=MemoryType.EPISODIC,
    limit=5,
)
```

An application can also retrieve across types and let rankers order the candidate set. Which approach is better depends on the task.

Examples:

- A question about what happened may benefit from episodic memories.
- A question about a confirmed configuration may benefit from semantic memories.
- A request to perform a task may benefit from procedural memories.
- A multi-step workflow may use working memory to track the current state while retrieving other types for relevant context.

Do not assume that filtering to one type is always best. A previous event may explain a current fact, and a procedure may depend on semantic knowledge.

## 12. Consolidation implications

Consolidation can help derive more compact or generalized knowledge from related memories.

For example:

1. Several episodic memories record deployment failures caused by missing environment variables.
2. A consolidation provider groups the related experiences.
3. The provider generates a supported generalization.
4. A `ConsolidationResult` records the source memory IDs.
5. `ConsolidationApplier` stores the consolidated result as a semantic memory.

The current `ConsolidationApplier` creates a semantic memory with source `"consolidation"` and stores source IDs and confidence in consolidation metadata. It does not delete the original memories.

The application must supply the consolidation provider and ensure that the generated content is accurate. Repeated observations do not automatically prove a general rule.

Procedural knowledge may also be derived from experience, but a validated procedure should be treated as an actionable method, not merely as a summary of events. The current applier's standard output type is semantic; it does not automatically classify a consolidated result as procedural.

## 13. Designing a memory policy

The four categories are most useful when connected to explicit application policies.

A policy might define:

| Policy question | Working | Episodic | Semantic | Procedural |
|---|---|---|---|---|
| When to create? | During active task execution | After a meaningful event | When a fact is established | When a method is validated |
| What to retain? | Active task state | Event and outcome context | Facts and general knowledge | Steps, conditions, and expected outcomes |
| What to update? | Current state and progress | Corrected event details | Changed or superseded facts | Revised or revalidated steps |
| What makes it stale? | Task completion or changed task state | Loss of relevance or changed context | New evidence or changed facts | Changed tools, environment, or procedure |
| What should be reviewed? | Task state and pending actions | Important historical experiences | Facts with uncertain or time-sensitive validity | Procedures with changed dependencies |

This table is a design aid, not an automated policy supplied by the package.

### Recommended safeguards

- Record the source of information where possible.
- Distinguish verified facts from inferences.
- Avoid storing secrets or unnecessary sensitive information.
- Keep the scope and preconditions of procedures explicit.
- Preserve source IDs when creating derived memories.
- Review or supersede outdated facts and procedures.
- Apply access control before retrieving or changing a memory.
- Test retrieval quality separately for different memory categories.

## 14. Common classification mistakes

### Treating every conversation turn as episodic memory

A conversation turn may contain a durable fact, a temporary instruction, or no useful memory at all. Use an extraction policy rather than storing every turn automatically.

### Treating a fact as a procedure

“The database is PostgreSQL” is semantic knowledge. “Run the migration command before starting the service” is procedural knowledge.

### Treating an event as a general fact

“One deployment failed because a variable was missing” is an episode. A generalized configuration requirement needs additional evidence.

### Assuming semantic and procedural memories can never change

These categories are often stable, but they are not immutable. Facts can become outdated, and procedures can stop working.

### Assuming persistence means validity

The lifecycle engine's persistent-type policy affects scoring. It does not verify whether a semantic fact is still true or whether a procedure still works.

### Assuming type selection automatically changes retrieval

The enum identifies the memory category. Retrieval behaviour changes only when the application filters by type or configures components that use the type.

## 15. Summary

The four memory types represent distinct roles:

- **Working:** information needed for the active task.
- **Episodic:** records of particular experiences.
- **Semantic:** facts and generalized knowledge.
- **Procedural:** methods and instructions for performing tasks.

The categories help an application decide how information should be created, retrieved, updated, reviewed, and retained. In Memory on Steroids, the types are explicit labels on `Memory` records. The application remains responsible for classification and policy, while the current lifecycle engine gives semantic and procedural memories a persistent-by-default scoring policy when no per-memory decay rate is set.

## 16. References and related documentation

- Sumers et al. (2023), [Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427).
- [Introduction](introduction.md)
- [CoALA architecture](coala-architecture.md)
- [Memory lifecycle](memory-lifecycle.md)
- [Core memory lifecycle implementation](../MEMORY_LIFECYCLE.md)
- [Storage](../core/storage.md)
- [Retrieval](../core/retrieval.md)
- [Consolidation](../core/consolidation.md)
- [Agent integration](../guides/agent-integration.md)
