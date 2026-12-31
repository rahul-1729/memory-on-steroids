# CoALA Architecture and Memory on Steroids

## 1. Purpose of this document

Memory on Steroids is inspired by **CoALA (Cognitive Architectures for Language Agents)**, a conceptual framework for organizing and designing language agents.

This document explains:

1. The central ideas in the CoALA research paper.
2. How CoALA organizes memory, actions, and decision-making.
3. How the ideas map to Memory on Steroids.
4. Which capabilities the package implements, partially supports, or leaves to the surrounding agent application.
5. Architectural directions that could extend the package over time.

The distinction between the research framework and the software implementation is important. CoALA describes a broader language-agent architecture. Memory on Steroids is a modular memory-management library. It does not implement a complete autonomous agent or the entire CoALA decision-making loop.

## 2. What is CoALA?

**Cognitive Architectures for Language Agents (CoALA)** was introduced by Theodore R. Sumers, Shunyu Yao, Karthik Narasimhan, and Thomas L. Griffiths.

The paper proposes a conceptual framework for understanding and designing language agents by drawing on ideas from cognitive science and classical AI.

The authors argue that language agents should be understood as more than an LLM connected to tools or a sequence of prompts. A language agent can be organized around three interacting dimensions:

1. **Information storage:** what information the agent retains and how it is organized.
2. **Action space:** how the agent interacts with its own memory and with the external environment.
3. **Decision-making procedure:** how the agent selects and executes actions over repeated decision cycles.

CoALA positions the LLM as a component within a larger cognitive architecture. Memory modules, action procedures, and the decision-making process provide the surrounding structure.

### The three dimensions

| Dimension | Main question | CoALA concepts |
|---|---|---|
| Information storage | What information is available to the agent? | Working and long-term memory |
| Action space | What can the agent do internally and externally? | Retrieval, reasoning, learning, grounding |
| Decision-making | How does the agent choose what to do next? | Planning and execution cycles |

The framework is useful because it separates concerns that are often combined in a single agent implementation.

For example, retrieving a memory, reasoning over retrieved information, writing a new memory, and calling an external API are different operations. A well-structured agent can give each operation an explicit role and policy.

## 3. CoALA memory architecture

CoALA divides memory into working memory and long-term memory.

<CodeBlock language="mermaid" editable>
flowchart TB
    WM["Working Memory<br/>Active decision-cycle information"]

    subgraph LTM["Long-Term Memory"]
        EM["Episodic Memory<br/>Past experiences"]
        SM["Semantic Memory<br/>Knowledge about the world and agent"]
        PM["Procedural Memory<br/>Skills, procedures, and code"]
    end

    WM <--> EM
    WM <--> SM
    WM <--> PM
</CodeBlock>

The diagram is a conceptual view. The arrows represent possible information movement through agent operations, not automatic behaviour supplied by Memory on Steroids.

### 3.1 Working memory

Working memory maintains active information used in the current decision cycle.

In CoALA, it can include:

- Current task instructions.
- Perceptual inputs and observations.
- Information generated through reasoning.
- Information retrieved from long-term memory.
- State carried forward from a previous decision cycle.

An important distinction in the paper is that working memory should not be equated with the LLM context window. Working memory is a structured representation of active state. The LLM prompt is assembled from a relevant subset of that state.

For example, an agent may have several active variables:

```python
working_state = {
    "task": "debug the deployment",
    "environment": "staging",
    "current_hypothesis": "DATABASE_URL is missing",
    "next_action": "inspect environment configuration",
}
```

This is illustrative application state, not a data structure implemented by Memory on Steroids.

### 3.2 Episodic memory

Episodic memory stores experiences from earlier decision cycles.

Examples include:

- Previous interactions.
- Tool execution outcomes.
- Task trajectories.
- Failures and their surrounding context.
- Observations made during earlier tasks.

An agent may retrieve relevant episodes during a later planning stage. It may also write a new episode after acting in the environment.

An episode should preserve enough context to distinguish what happened from what the agent later inferred from it.

### 3.3 Semantic memory

Semantic memory stores knowledge about the world and the agent itself.

Examples include:

- Facts and concepts.
- Domain knowledge.
- Information about entities and relationships.
- Generalized knowledge derived from earlier experiences.
- Knowledge retrieved from an external source.

The paper discusses both read-oriented semantic stores and language agents that can write new knowledge into semantic memory through learning.

Semantic memory is not necessarily immutable. New evidence can change what an agent should believe.

### 3.4 Procedural memory

CoALA's treatment of procedural memory is broader than a collection of natural-language instructions.

The paper describes two forms:

- **Implicit procedural knowledge:** knowledge encoded in the language model's parameters.
- **Explicit procedural knowledge:** knowledge represented in the agent's code.

The code can include procedures for reasoning, retrieval, grounding, learning, and decision-making.

This distinction matters. A checklist stored as a `Memory` record can represent procedural information for an application, but it is not equivalent to the full procedural memory described by CoALA. The agent still needs executable code and policies to perform actions.

The paper also highlights that changing procedural memory can be riskier than updating episodic or semantic memory. Modifying executable procedures or model parameters can introduce bugs or undermine intended constraints.

## 4. CoALA action space

CoALA separates actions into two broad groups:

- **Internal actions:** operate on the agent's internal memory and state.
- **External actions:** interact with the environment.

<CodeBlock language="mermaid" editable>
flowchart TB
    A["Agent Action Space"]
    A --> I["Internal Actions"]
    A --> E["External Actions"]

    I --> R["Retrieval<br/>Read long-term memory"]
    I --> RS["Reasoning<br/>Read/write working memory"]
    I --> L["Learning<br/>Write long-term memory"]

    E --> G["Grounding<br/>Interact with environment"]
</CodeBlock>

### 4.1 Retrieval

Retrieval reads information from long-term memory and makes it available to working memory.

Examples:

- Search episodic memory for a similar previous task.
- Retrieve semantic knowledge about an entity.
- Retrieve a procedure relevant to the requested action.

Retrieval is not the same as reasoning. Retrieval selects information that already exists; reasoning processes available information to produce or update working state.

### 4.2 Reasoning

Reasoning uses the LLM to process working memory and generate new information.

It can:

- Summarize an observation.
- Interpret retrieved information.
- Compare possible explanations.
- Update a task plan.
- Generate candidate actions.
- Produce a conclusion that may later be stored through a learning action.

In the CoALA description, reasoning reads from and writes to working memory. The result may support decision-making or a later learning action.

### 4.3 Learning

Learning writes information to long-term memory.

The paper discusses different forms of learning, including:

- Updating episodic memory with experience.
- Updating semantic memory with newly acquired knowledge.
- Modifying procedural memory, including agent code or model parameters.

These operations have different risk profiles. Writing an episode is not equivalent to changing executable agent code.

### 4.4 Grounding

Grounding actions interact with an external environment.

Examples include:

- Sending a message to a human.
- Calling an API.
- Navigating a website.
- Controlling a robot.
- Executing a command in a digital environment.

Grounding produces observations that can feed into the next decision cycle.

## 5. CoALA decision-making loop

CoALA describes decision-making as a repeated cycle with planning and execution stages.

<CodeBlock language="mermaid" editable>
flowchart TD
    O["Observation / Current State"]
    P["Planning"]
    PR["Propose candidate actions"]
    EV["Evaluate candidates"]
    SE["Select an action"]
    EX["Execution"]
    ACT{"Selected action"}
    GR["Grounding action<br/>Interact with environment"]
    LE["Learning action<br/>Write to long-term memory"]
    NEW["New observation or updated state"]

    O --> P
    P --> PR
    PR --> EV
    EV --> SE
    SE --> EX
    EX --> ACT
    ACT --> GR
    ACT --> LE
    GR --> NEW
    LE --> NEW
    NEW --> O
</CodeBlock>

The stages can be understood as follows.

### Planning stage

During planning, the agent can use retrieval and reasoning to:

1. Inspect the current state.
2. Retrieve relevant long-term memories.
3. Propose candidate actions.
4. Evaluate candidate actions.
5. Select an action to execute.

The paper allows reasoning and retrieval to interleave or repeat during planning. The process need not be a single linear LLM call.

### Execution stage

The selected action is executed. Depending on the decision, this may be:

- A grounding action that affects the external environment.
- A learning action that updates long-term memory.

The environment or internal memory state may then produce new observations. The decision cycle begins again.

### Why the loop matters

The loop connects memory to behaviour.

A memory system that only stores and retrieves information is not, by itself, a complete agent architecture. The agent must decide:

- When retrieval is needed.
- Which memory modules to consult.
- Whether new information should be stored.
- Whether an action is safe and useful.
- How observations should influence future decisions.

These decisions belong to the surrounding agent architecture unless an application explicitly implements them as part of its memory layer.

## 6. Mapping CoALA to Memory on Steroids

Memory on Steroids adopts selected ideas from CoALA, especially the organization and management of memory. The mapping below describes the current package implementation, not a claim of full CoALA compliance.

| CoALA concept | Related package component | Current support |
|---|---|---|
| Working, episodic, semantic, procedural categories | `MemoryType` and `Memory` | Implemented as record categories |
| Long-term memory storage | `MemoryStore`, `InMemoryStore` | Storage abstraction and in-memory implementation |
| Structured memory access | `MemoryQuery` and `MemoryStore.search()` | Implemented structured filters |
| Retrieval | `RetrievalEngine` | Implemented filtering, ranking, fusion, pagination |
| Relevance ranking | `MemoryRanker`, BM25, `SemanticRanker` | Implemented interfaces and rankers |
| Combining ranking signals | `RankFusion` | Implemented weighted reciprocal rank fusion |
| Memory lifecycle scoring | `LifecycleEngine` | Implemented exponential and hybrid strategies, with optional adaptive strategy |
| Learning from feedback | Adaptive learning components | Implemented feedback-driven lifecycle prioritization |
| Experience-to-knowledge consolidation | Consolidation components | Implemented grouping/provider workflow and semantic-memory application |
| Reasoning over working memory | External LLM or agent | Not implemented by the package |
| Grounding and tool execution | External agent or tool runtime | Not implemented by the package |
| Agent planning and action selection | External agent decision procedure | Not implemented by the package |
| LLM parameter updates | External model-training system | Not implemented by the package |
| Automatic memory extraction and classification | External application logic | Not implemented as a general automatic pipeline |

### 6.1 Memory representation

The package defines the four memory categories through `MemoryType`:

```python
from memory_on_steroids.types import MemoryType

print(MemoryType.WORKING)
print(MemoryType.EPISODIC)
print(MemoryType.SEMANTIC)
print(MemoryType.PROCEDURAL)
```

A `Memory` record contains content, type, importance, timestamps, access information, optional decay rate, source, and metadata.

The type is an explicit classification supplied by the application. The package does not infer the category from the content.

### 6.2 Storage

The `MemoryStore` abstraction defines the contract for memory-record storage. The current built-in record backend is `InMemoryStore`.

The storage abstraction allows an application to provide another backend without coupling the retrieval engine to a specific database implementation.

Important boundary: JSON and SQLite backends in the package persist **adaptive model state**. They are not built-in persistent backends for ordinary `Memory` records.

### 6.3 Retrieval

`RetrievalEngine` coordinates the retrieval pipeline:

1. Build a structured `MemoryQuery`.
2. Ask the configured store for candidate memories.
3. Run configured rankers.
4. Optionally calculate lifecycle scores and create a lifecycle ranking.
5. Fuse ranking lists when ranking sources are configured.
6. Apply offset and limit after ranking and fusion.

The engine can filter by memory type, source, metadata, and creation-time bounds through the storage query.

A query string is passed to rankers. The built-in `InMemoryStore.search()` does not perform semantic or full-text matching on that string.

The package includes:

- `BM25Ranker` for lexical ranking.
- `SemanticRanker` for cosine similarity using an injected embedding provider.
- `RankFusion` for combining ranking lists.

The package does not bundle a concrete embedding model or embedding service.

### 6.4 Lifecycle management

`LifecycleEngine` scores memories using a configured strategy.

The current strategies include:

- Exponential decay.
- Hybrid decay.
- Adaptive scoring when an `AdaptiveStrategy` is supplied.

Semantic and procedural memories receive a persistent-by-default lifecycle score when their per-memory `decay_rate` is `None`. An explicit per-memory decay rate overrides that default. This is a package policy, not a universal claim made by CoALA.

A lifecycle score is a ranking signal. A low score does not automatically delete a memory.

### 6.5 Adaptive learning

The adaptive learning subsystem uses feedback to update a model that influences lifecycle prioritization.

The main flow includes:

- `AdaptiveFeedback`
- `AdaptiveFeatureExtractor`
- `AdaptiveLearner`
- `AdaptiveLearningCoordinator`
- `AdaptiveStateStore`
- `AdaptiveStrategy`

Adaptive model state can be stored using the in-memory, JSON, or SQLite adaptive-state backends.

This is a bounded form of learning related to memory prioritization. It is not equivalent to updating LLM parameters, autonomously rewriting agent code, or implementing all learning mechanisms discussed in CoALA.

### 6.6 Consolidation

The consolidation subsystem supports a workflow for deriving consolidated memories from related source memories.

At a high level:

1. Select candidate memories.
2. Group related candidates.
3. Ask an injected consolidation provider to produce a result for each group.
4. Validate the returned source-memory identifiers.
5. Apply the result through `ConsolidationApplier`.

The current applier creates a semantic memory and records source IDs and confidence in metadata. It does not delete the original source memories.

The package does not supply an LLM consolidation provider. The application must provide the provider and validate the quality of generated knowledge.

## 7. What Memory on Steroids does not implement

The following are deliberate boundaries of the current library.

### 7.1 No agent execution loop

The package does not decide which action an agent should take next. It does not implement CoALA's complete planning and execution procedure.

The application remains responsible for:

- Interpreting user input.
- Maintaining active task state.
- Selecting tools.
- Calling external systems.
- Handling observations.
- Deciding when a task is complete.

### 7.2 No built-in reasoning model

The package does not include an LLM, prompt orchestration system, or reasoning engine. It can provide memories and ranking signals to an application that uses an LLM.

### 7.3 No automatic memory extraction pipeline

The package does not automatically turn every conversation, tool result, or observation into a memory.

The application must decide:

- Whether information is worth retaining.
- Which memory type applies.
- How to summarize or normalize the content.
- What source and metadata to attach.
- Whether the information is verified or inferred.

### 7.4 No built-in grounding or tool execution

The package does not call external APIs, browse websites, execute shell commands, or control physical environments. Those are responsibilities of the agent runtime.

### 7.5 No autonomous code or model modification

Adaptive memory prioritization should not be confused with self-modifying agent code or LLM fine-tuning. The package's adaptive subsystem updates its memory-prioritization model from feedback.

## 8. A practical integration pattern

A surrounding agent can use Memory on Steroids as its memory-management layer.

<CodeBlock language="mermaid" editable>
flowchart TD
    USER["User / Environment"]
    AGENT["Agent Runtime<br/>Planning and reasoning"]
    RET["Memory on Steroids<br/>RetrievalEngine"]
    STORE["MemoryStore"]
    LLM["LLM"]
    TOOLS["External tools / APIs"]
    LEARN["Memory update and feedback"]
    ADAPT["Adaptive learning"]
    CONS["Optional consolidation"]

    USER --> AGENT
    AGENT --> RET
    RET <--> STORE
    RET --> AGENT
    AGENT <--> LLM
    AGENT <--> TOOLS
    AGENT --> LEARN
    LEARN --> STORE
    LEARN --> ADAPT
    STORE --> CONS
    CONS --> STORE
</CodeBlock>

The following example illustrates the boundary between the agent and the memory library. The agent decides when to retrieve and what to store.

```python
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType

# Memory subsystem
store = InMemoryStore()
retrieval = RetrievalEngine(store=store)

# Agent receives a task.
user_request = "Help me prepare the next deployment."

# The agent decides to retrieve relevant memories.
memories = retrieval.retrieve(
    query="deployment process and previous deployment issues",
    limit=5,
)

# The surrounding application would pass these memories,
# together with the current task, to its LLM or reasoning layer.
memory_context = [memory.content for memory in memories]

# The agent performs its own reasoning and tool execution here.
# This package does not implement those operations.

# After observing a useful outcome, the application decides
# whether to store a new memory.
store.add(
    Memory(
        content="The staging deployment requires DATABASE_URL to be configured.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        source="deployment-agent",
    )
)
```

This example intentionally does not show an LLM call or tool execution. Those depend on the agent framework and runtime chosen by the application.

## 9. Architectural principles derived from this mapping

The following principles guide the design of a memory-management layer inspired by CoALA.

### 9.1 Separate memory operations

Storage, retrieval, ranking, lifecycle scoring, adaptive learning, and consolidation should have clear interfaces and responsibilities.

This makes individual components easier to test and replace.

### 9.2 Keep the memory layer framework-agnostic

A memory subsystem should not require a specific LLM provider or agent framework.

The application should be able to integrate it with a custom agent loop, LangChain, Google ADK, or another compatible runtime without changing the core memory abstractions.

### 9.3 Treat memory categories as meaningful distinctions

Working, episodic, semantic, and procedural memories serve different roles. Applications should be able to apply different retrieval and retention policies without assuming that a type label automatically enforces those policies.

### 9.4 Separate relevance from lifecycle

A memory can be old but highly relevant. Another can be recent but irrelevant.

Retrieval relevance and lifecycle priority are different signals. Combining them should be explicit and configurable.

### 9.5 Make learning feedback-driven and bounded

Feedback can improve memory prioritization, but the feedback signal must be meaningful. Merely retrieving or exposing a memory should not automatically count as evidence that it was useful.

### 9.6 Preserve provenance during consolidation

When multiple memories produce a generalized memory, the system should retain the source identifiers and relevant confidence information. This supports auditing and future correction.

### 9.7 Treat forgetting and mutation as explicit operations

A robust memory architecture needs a policy for correcting, superseding, and deleting information. Low lifecycle priority is not the same as deletion, and consolidation should not silently erase source records.

## 10. Future architectural directions

The following are possible directions for future development. They should not be interpreted as current package features.

| Direction | Motivation | Possible design question |
|---|---|---|
| Persistent memory-record backends | Retain memories across process restarts | Which storage guarantees should the interface require? |
| Memory extraction interfaces | Standardize application-to-memory ingestion | How should extraction, validation, and classification be separated? |
| Category-aware policies | Give memory types distinct management behaviour | Which policies belong in the core library versus the application? |
| Temporal and validity metadata | Represent changing facts and time-bounded knowledge | How should a memory be marked as superseded or invalid? |
| Contradiction handling | Prevent incompatible facts from silently coexisting | How should evidence and authority affect resolution? |
| Controlled forgetting | Support deletion and retention requirements | How can deletion propagate to derived memories and indexes? |
| Richer consolidation | Improve generalization across episodes | How should provenance, uncertainty, and verification be represented? |
| Retrieval evaluation | Measure retrieval quality systematically | Which datasets and metrics reflect real agent tasks? |
| Agent adapters | Reduce integration work | Which framework-specific adapters are worth maintaining? |
| Decision-loop integration | Connect memory operations to planning policies | Should this remain outside the core memory package? |

The separation between the memory library and the agent runtime should remain an explicit design choice. Expanding the package does not require absorbing every part of a cognitive architecture.

## 11. Summary

CoALA organizes language agents around three dimensions:

- **Memory:** working memory and long-term episodic, semantic, and procedural memory.
- **Actions:** internal retrieval, reasoning, and learning, alongside external grounding.
- **Decision-making:** repeated planning and execution cycles.

Memory on Steroids is inspired by this model but focuses on the memory-management part of the architecture.

It provides typed memory records, storage abstractions, retrieval and ranking, lifecycle scoring, feedback-driven adaptive prioritization, and consolidation interfaces. It does not provide the LLM reasoning layer, grounding tools, automatic extraction, or complete agent decision loop.

This boundary is intentional: the package can serve as a reusable memory subsystem inside different agent architectures.

## 12. References

### Primary research

1. **Sumers, T. R., Yao, S., Narasimhan, K., and Griffiths, T. L. (2023).** *Cognitive Architectures for Language Agents.*  
   arXiv:2309.02427.  
   https://arxiv.org/abs/2309.02427

2. **Published version:** *Cognitive Architectures for Language Agents.* Transactions on Machine Learning Research, 2024.  
   https://openreview.net/forum?id=1i6ZCyf1QJ

### Related research

3. **Yao et al. (2022).** *ReAct: Synergizing Reasoning and Acting in Language Models.*  
   https://arxiv.org/abs/2210.03629

4. **Park et al. (2023).** *Generative Agents: Interactive Simulacra of Human Behavior.*  
   https://arxiv.org/abs/2304.03442

### Related project documentation

- [Introduction](introduction.md)
- [Memory types](memory-types.md)
- [Software architecture](../ARCHITECTURE.md)
- [Cognitive architecture overview](../COGNITIVE_ARCHITECTURE.md)
- [Memory lifecycle](../MEMORY_LIFECYCLE.md)
- [Adaptive learning](../ADAPTIVE_LEARNING.md)
- [Storage](../core/storage.md)
- [Retrieval](../core/retrieval.md)
- [Consolidation](../core/consolidation.md)
- [Agent integration](../guides/agent-integration.md)
