# Cognitive Architecture

## 1. Purpose

This document describes the cognitive concepts that inform Memory on Steroids and establishes terminology for users and contributors. It explains how the project draws on **CoALA: Cognitive Architectures for Language Agents** while keeping a clear boundary between a research framework and the functionality implemented by this package.

Memory on Steroids is a modular memory-management library for AI agents. It translates selected ideas about memory organization, retrieval, learning, and consolidation into software components. It does not implement a complete cognitive architecture or a complete language-agent runtime.

**Primary reference:** Sumers et al. (2023), [Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427).

## 2. CoALA and the scope of this project

CoALA offers a framework for reasoning about language agents using concepts from cognitive architectures. It describes an agent in terms of memory, decision-making, and action, and distinguishes different kinds of memory and operations that act on them.

The relationship is inspiration, not one-to-one implementation. Memory on Steroids focuses on the memory-management layer that an agent may call as part of a larger control loop. The package does not provide:

- An LLM or language-model inference runtime.
- A complete agent loop, planner, or decision-making system.
- External tool execution or environment interaction.
- A built-in embedding model or mandatory vector database.
- A universal implementation of every operation discussed in CoALA.

An application or agent framework remains responsible for deciding when to store, retrieve, revise, consolidate, or act on information. The library provides interfaces and components for selected memory operations.

### 2.1 Conceptual model versus implementation

| Concept | Meaning in cognitive architecture | Treatment in Memory on Steroids |
|---|---|---|
| Memory | Information available to support an agent's behaviour | Structured `Memory` records and memory-management components |
| Working, episodic, semantic, procedural | Different functional categories of memory | Represented by `MemoryType` values |
| Retrieval | Selecting stored information relevant to a task | `RetrievalEngine` and pluggable rankers |
| Learning | Updating knowledge or behaviour from experience or feedback | Adaptive lifecycle model updates through the adaptive-learning components |
| Consolidation | Forming more general representations from experiences | Pluggable consolidation pipeline and `ConsolidationApplier` |
| Decision-making | Choosing what the agent should do | Outside the package's scope |
| Action | Executing an operation in an environment or through a tool | Outside the package's scope |

The table is deliberately scoped. A concept appearing in the research framework does not imply that the package implements the full concept.

## 3. The four memory types

The project uses four memory categories: working, episodic, semantic, and procedural. They describe the functional role of information, not merely a storage format or database table. The categories should influence how an application creates, retrieves, maintains, and updates memories.

The corresponding enum values are `MemoryType.WORKING`, `MemoryType.EPISODIC`, `MemoryType.SEMANTIC`, and `MemoryType.PROCEDURAL`.

### 3.1 Working memory

Working memory contains information currently needed to perform an active task.

Examples include:

- The current task objective and constraints.
- Active conversation or session state.
- Intermediate observations and tool results.
- The current plan and pending actions.
- Context retrieved for the task currently being handled.

Typical characteristics:

- Task-dependent and frequently updated.
- Often short-lived or scoped to a session or task.
- May be cleared, archived, or transferred when the task finishes.
- Should prioritize immediate usefulness and relevance.

Working memory should not become an unfiltered copy of the entire conversation history. An application should retain only the context needed to support the active task and its expected continuation.

### 3.2 Episodic memory

Episodic memory represents particular events and experiences. It preserves information about what happened in a particular context.

Examples include:

- A previous user interaction.
- A tool call and its result.
- A completed task and its outcome.
- A failed execution and the observed cause.
- Feedback associated with a specific event or interaction.

Where appropriate, an episodic record can preserve the task, circumstances, action, outcome, timestamp, and source. Its value often depends on the ability to reconstruct the context in which the event occurred.

Typical characteristics:

- Experience-oriented and context-dependent.
- Useful when recalling or comparing similar situations.
- Recency may influence retrieval priority, but age alone does not determine value.
- Significant experiences may remain useful for a long time.

An old failure can still be valuable when the same conditions recur. Conversely, a recent event is not automatically important merely because it is recent.

### 3.3 Semantic memory

Semantic memory represents generalized knowledge, facts, concepts, and relationships. It captures what is believed to be known beyond one particular event.

Examples include:

- A verified fact about a project.
- A programming concept.
- A generalized lesson supported by multiple experiences.
- A stable preference that has been appropriately established.
- A relationship between concepts.

Semantic memory is not simply an episodic record with a different label. It represents information intended to be reusable across situations, rather than a record of one specific occurrence.

Typical characteristics:

- Generalized and reusable.
- Often relatively stable.
- Should be corrected or superseded when reliable evidence changes.
- Should not lose priority solely because time has passed.

Stable does not mean permanently correct. Facts can become outdated, sources can be disproven, and new evidence can require a correction. Semantic knowledge should therefore be updateable, with provenance retained where possible.

### 3.4 Procedural memory

Procedural memory represents how to perform a task. It stores reusable methods, skills, workflows, and strategies, including relevant preconditions.

Examples include:

- A validated workflow.
- A sequence of steps for using a tool.
- A debugging method.
- A reusable skill or strategy.
- An operational procedure with known preconditions.

Typical characteristics:

- Action-oriented and reusable.
- May be specific to a tool, environment, or set of preconditions.
- Should be revised when execution evidence or environmental changes justify revision.
- Should not decay merely because it is old.

A procedure that worked in one environment should not automatically be generalized to every environment. Its applicability depends on whether the relevant tools, versions, permissions, and preconditions still hold.

## 4. Memory categories and lifecycle policy

The four categories should not be treated as if they all have the same retention requirements.

| Memory type | Primary question | Example | Lifecycle consideration |
|---|---|---|---|
| Working | What is relevant to the active task? | Current task state | Task scope, completion, and cleanup |
| Episodic | What happened? | A previous deployment failure | Context, importance, recency, and recurrence |
| Semantic | What is known? | A verified project requirement | Stable by default; revise when evidence changes |
| Procedural | How is it done? | A validated deployment workflow | Stable by default; revise when execution or environment changes |

### 4.1 Why universal time-based decay is inappropriate

Time passing is not, by itself, evidence that information has become irrelevant, false, or less useful. A lifecycle policy should distinguish at least three questions:

1. **Relevance:** Is this memory useful for the current task?
2. **Validity:** Is the information still correct under current evidence and conditions?
3. **Retention:** Should the system continue to keep the record?

These questions are related, but they are not interchangeable. A memory can remain valid while being irrelevant to the current query. A memory can be relevant but no longer valid. A record can also be worth retaining for audit or historical context even when it should not influence a current decision.

The project's design principle is therefore **no universal time-based decay**. Working and episodic memories may benefit from recency-sensitive policies, while semantic and procedural knowledge should generally remain stable unless evidence or context warrants an update.

### 4.2 Current implementation behaviour

The current `LifecycleEngine` implements one specific part of this principle:

- Semantic and procedural memories receive a lifecycle score of `1.0` when their `decay_rate` is `None`.
- Setting a per-memory `decay_rate` explicitly opts that memory into the configured lifecycle strategy.
- Other memory types use the memory's explicit `decay_rate`, when present, or `MemoryConfig.default_decay_rate` otherwise.
- Setting `MemoryConfig.enable_decay` to `False` makes lifecycle scoring return `1.0` for every memory.

This is a lifecycle scoring rule, not a complete truth-maintenance or knowledge-validation system. The package does not automatically detect stale facts, verify a procedure against its environment, or decide that a memory should be deleted. Those responsibilities remain with the application and its evidence-handling workflow.

The persistent-by-default policy is an implementation choice informed by the broader design principle. It should not be presented as a universal rule of CoALA.

## 5. Memory, decision-making, and action

A useful high-level model of an agent separates three responsibilities:

- **Memory** makes previously stored information available to support current behaviour.
- **Decision-making** interprets the current task and available information, then selects what to do.
- **Action** performs an operation, such as calling a tool or interacting with an environment.

These responsibilities interact in a loop. An agent may observe a situation, retrieve relevant memories, reason about the available information, act, evaluate the outcome, and store a useful experience. The loop is conceptual; a specific agent framework may organize these steps differently.

Memory on Steroids supports selected memory-related steps in that loop. It does not decide which tool an agent should call or execute that tool on the agent's behalf.

```mermaid
flowchart TD
    O[Task or observation] --> D[Agent decision-making]
    D --> R[Retrieve relevant memories]
    R --> D
    D --> A[Agent action or tool execution]
    A --> E[Observe outcome]
    E --> S[Store useful experience]
    S --> C[Optional consolidation or learning]
    C --> R
```

The diagram illustrates a possible integration pattern, not a mandatory execution sequence implemented by the library.

## 6. From experience to generalized knowledge

An agent can retain an experience without having learned a general lesson from it. Episodic records and semantic knowledge serve different purposes and should not be conflated.

Consider a deployment example:

1. A deployment fails because a required environment variable is missing.
2. The failure is recorded as an episodic memory, including the relevant context and observed outcome.
3. Similar failures are observed in other deployments.
4. The application evaluates whether the observations support a broader pattern, including possible counterexamples and differences in environment.
5. If the evidence is sufficient, a generalized semantic memory may be created: required environment variables should be checked before deployment.
6. The derived memory retains references to its source experiences where supported.

This process is an illustration of a responsible knowledge workflow, not an automatic guarantee provided by repetition. Repeated observations can share the same underlying cause, be incomplete, or be misleading. A consolidation provider should not be treated as an oracle, and generated content should be validated according to the application's risk level.

### 6.1 Consolidation and provenance

Consolidation is the process of deriving a more general representation from one or more source memories. It should preserve the distinction between source experience and derived knowledge.

The current consolidation components support provenance by recording source memory IDs in the metadata of a consolidated memory. The applier creates the consolidated memory but does not delete the original source memories. This supports traceability, although it does not by itself provide full versioning, contradiction resolution, or dependency-aware unlearning.

## 7. Adaptability and self-improvement

An adaptive agent changes some aspect of its future behaviour in response to feedback or new evidence. This does not necessarily require changing the underlying LLM weights. Adaptation can occur through:

- Memory priority or lifecycle models.
- Retrieval policies and ranking weights.
- Stored knowledge that has been validated or corrected.
- Procedures and strategies that have been evaluated.
- Agent configuration.

Memory on Steroids includes an adaptive lifecycle path that updates a model using feedback and persists adaptive model state through a configurable state store. That capability should not be confused with a general-purpose agent self-improvement engine. In particular, the current adaptive lifecycle model concerns lifecycle scoring features; it does not autonomously rewrite the agent's reasoning policy or validate arbitrary new knowledge.

Self-improvement must be evaluated. A model-generated explanation that a change is better is not sufficient evidence that the change improved performance. Prefer measurable outcomes, external checks, reproducible tests, and rollback paths. Where possible, compare behaviour before and after adaptation using a fixed evaluation dataset or controlled workload.

## 8. Unlearning, correction, and supersession

Unlearning refers broadly to preventing incorrect, obsolete, or unwanted information from improperly influencing future behaviour. It is not equivalent to applying time-based decay or deleting a record without considering its dependencies.

A responsible correction workflow may need to:

1. Identify the incorrect or outdated memory.
2. Determine whether other memories were derived from it.
3. Correct, supersede, or invalidate dependent knowledge where appropriate.
4. Preserve an audit trail when the application requires it.
5. Verify that retrieval and downstream decisions no longer rely on the invalid information.

The current package does not implement a complete unlearning or dependency-propagation system. Its consolidation metadata can preserve source IDs, but contributors should not infer that this provides automatic dependency tracking or cascading correction.

## 9. Architectural principles for contributors

1. Keep working, episodic, semantic, and procedural memory conceptually distinct.
2. Do not assume all memories need the same retention or ranking policy.
3. Do not equate age with irrelevance, invalidity, or low utility.
4. Treat semantic and procedural knowledge as stable by default, but not immutable.
5. Preserve context and provenance when the data model supports them.
6. Treat observations, generalizations, and validated procedures as different levels of evidence.
7. Do not automatically promote every experience into semantic or procedural memory.
8. Make learning and adaptation observable, measurable, and testable.
9. Keep memory management independent of any specific LLM or agent framework.
10. Distinguish current implementation from research concepts and proposed capabilities.
11. Discuss significant changes to public interfaces and lifecycle semantics before implementation.

## 10. Related project documentation

- [Architecture](ARCHITECTURE.md): software components, responsibilities, and data flows.
- [Memory lifecycle](MEMORY_LIFECYCLE.md): lifecycle scoring and decay strategies.
- [Adaptive learning](ADAPTIVE_LEARNING.md): feedback-driven adaptive lifecycle model.
- [Design decisions](DESIGN_DECISIONS.md): project-level architectural principles and trade-offs.
- [Roadmap](ROADMAP.md): planned work, which should not be confused with implemented functionality.

## 11. References

- Sumers, T. R., Yao, S., Narasimhan, K., and others (2023), [Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427).
- Yao et al. (2022), [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629).
- Park et al. (2023), [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442).
