# Roadmap

Memory on Steroids is a modular, framework-agnostic memory-management library for AI agents, inspired by the CoALA cognitive architecture.

This roadmap describes the project's current baseline and possible directions for future development. It is a planning document, not a guarantee of delivery dates. Items under **Planned** or **Exploratory** are not part of the current release unless explicitly stated otherwise.

For architectural principles and implementation boundaries, see:

- [Architecture](ARCHITECTURE.md)
- [Cognitive Architecture](COGNITIVE_ARCHITECTURE.md)
- [Memory Lifecycle](MEMORY_LIFECYCLE.md)
- [Adaptive Learning](ADAPTIVE_LEARNING.md)
- [Design Decisions](DESIGN_DECISIONS.md)

## 1. Current baseline: version 0.1.0

The `0.1.0` release establishes the initial memory-management foundations.

### Memory representation and storage

- [x] Structured `Memory` model with content, memory type, importance, access information, timestamps, source, and metadata.
- [x] Four memory categories: working, episodic, semantic, and procedural.
- [x] `MemoryQuery` for structured filtering.
- [x] `MemoryStore` abstraction.
- [x] `InMemoryStore` implementation with add, get, update, delete, list, and filtered search operations.

**Boundary:** `InMemoryStore` stores memory records in process memory. It does not persist them across application restarts. The existence of JSON and SQLite adaptive-state backends does not provide durable memory-record storage.

### Retrieval and ranking

- [x] `MemoryRanker` abstraction.
- [x] BM25 lexical ranking.
- [x] Semantic ranking through an injected `EmbeddingProvider`.
- [x] Weighted Reciprocal Rank Fusion.
- [x] Configurable ranker composition and ranking weights.
- [x] Optional lifecycle ranking in the retrieval pipeline.
- [x] Offset and limit applied after ranking and fusion.

**Boundary:** The package defines the embedding-provider interface but does not bundle a concrete embedding model or hosted embedding service. Storage filtering, lexical ranking, semantic ranking, lifecycle scoring, and fusion are distinct stages.

### Lifecycle management

- [x] `MemoryConfig` and `LifecycleEngine`.
- [x] Exponential and hybrid lifecycle strategies.
- [x] Optional adaptive lifecycle strategy through dependency injection.
- [x] Per-memory decay-rate override.
- [x] Decay can be disabled through configuration.
- [x] Semantic and procedural memories receive a persistent-by-default score when no per-memory decay rate is set.

**Boundary:** A persistent-by-default score is not the same as automatic validation, contradiction resolution, or protection from becoming stale. Those knowledge-management capabilities remain future work.

### Adaptive learning

- [x] Feedback and adaptive-model data structures.
- [x] Explicit lifecycle feature extraction.
- [x] Online learning updates.
- [x] Per-agent adaptive model state.
- [x] Cold-start baseline behaviour through a minimum-sample threshold in adaptive lifecycle scoring.
- [x] In-memory, JSON, and SQLite adaptive-state stores.

**Boundary:** Feedback is supplied by the integrating application. The library does not independently infer whether a memory was useful, and adaptive lifecycle scoring is not the same as semantic query relevance.

### Consolidation

- [x] Candidate selection abstraction.
- [x] Similarity-provider and grouping abstractions.
- [x] Threshold-based memory grouping.
- [x] Consolidation provider interface.
- [x] Validation of consolidation group coverage and source references.
- [x] Separate consolidation application step.
- [x] Consolidation provenance metadata and source-memory tracking.

**Boundary:** The core package does not bundle an LLM-based consolidation provider. The consolidation engine does not itself persist results; applying a validated result is a separate operation.

### Evaluation and observability

- [x] Retrieval evaluation dataset and case models.
- [x] Precision, recall, NDCG, and reciprocal-rank metrics.
- [x] Retrieval evaluator.
- [x] Event-emitter and observer abstractions.

**Boundary:** The evaluation module provides metrics and evaluation plumbing, not a universal benchmark dataset or a claim that one ranking configuration is optimal. Observability is vendor-neutral and does not require a particular telemetry service.

## 2. Near-term priorities

These areas are intended to strengthen correctness, reliability, and usability before the project expands into more advanced memory capabilities.

### 2.1 Correctness and lifecycle reliability

- [ ] Review and fix lifecycle strategy integration defects, including agent-identifier requirements that should only apply to strategies that need them.
- [ ] Add regression tests for every lifecycle strategy through `LifecycleEngine`, not only for direct strategy calls.
- [ ] Define and test behaviour for missing, future, and boundary timestamps.
- [ ] Clarify the relationship between per-memory decay rates and global lifecycle configuration.
- [ ] Document the exact semantics of `enable_decay=False`.
- [ ] Add lifecycle policy tests for all four memory types.

### 2.2 Storage contract and persistent memory records

- [ ] Publish a storage-backend conformance test suite.
- [ ] Define concurrency, transaction, and durability expectations for custom stores.
- [ ] Design the first persistent memory-record backend.
- [ ] Add schema and migration guidance before committing to a persistent storage format.
- [ ] Clarify metadata filtering capabilities and backend-specific limitations.
- [ ] Test behaviour under concurrent reads and writes for backends that claim concurrency support.

The first persistent backend should be selected based on concrete application requirements, operational complexity, and portability. It should not be added merely to make the feature list longer.

### 2.3 Documentation and developer experience

- [ ] Complete and cross-check the getting-started documentation.
- [ ] Add executable examples for core workflows.
- [ ] Add a custom `MemoryStore` implementation guide.
- [ ] Add a custom ranker and embedding-provider guide.
- [ ] Add agent-framework integration examples without coupling the core package to one framework.
- [ ] Document public APIs, validation behaviour, and common failure modes.
- [ ] Establish a repeatable documentation and example validation process.

## 3. Medium-term development areas

### 3.1 Retrieval quality and evaluation

- [ ] Add reproducible retrieval evaluation datasets.
- [ ] Establish baseline metrics for lexical, semantic, lifecycle, and fused retrieval.
- [ ] Add benchmark workloads with different memory distributions and query types.
- [ ] Investigate context-aware retrieval signals.
- [ ] Study query-dependent ranking and ranking-weight selection.
- [ ] Evaluate retrieval behaviour across memory types.
- [ ] Document how to interpret evaluation results and avoid overfitting ranking weights.

**Research direction:** Explore decision-aware retrieval, where candidate selection and ranking account for the agent's current task or intended action. This should remain experimental until it can be evaluated against representative workloads.

### 3.2 Lifecycle and retention policies

- [ ] Design explicit expiration and archival semantics.
- [ ] Separate decay, expiration, archival, invalidation, and deletion in the public model.
- [ ] Explore configurable lifecycle policies by memory type and application context.
- [ ] Define how applications can restore or reactivate memories.
- [ ] Evaluate lifecycle policies against realistic usage traces.
- [ ] Add safeguards against unintended loss of high-value information.

A decay score should not silently imply that a memory has been deleted or archived. These are different lifecycle operations and should have explicit semantics.

### 3.3 Knowledge quality and consolidation

- [ ] Improve consolidation evaluation and diagnostics.
- [ ] Explore contradiction detection between candidate and existing knowledge.
- [ ] Design temporal validity and supersession representations.
- [ ] Explore evidence aggregation across repeated experiences.
- [ ] Define confidence semantics and calibration expectations.
- [ ] Investigate dependency-aware provenance beyond metadata.
- [ ] Design controlled correction and unlearning workflows.

**Research direction:** Episodic-to-semantic consolidation should be evidence-driven. Repetition alone should not be treated as proof that a generalized fact or procedure is correct.

### 3.4 Adaptive learning robustness

- [ ] Evaluate cold-start behaviour across different agent workloads.
- [ ] Study sensitivity to noisy, delayed, sparse, and contradictory feedback.
- [ ] Add diagnostics for model updates and feature distributions.
- [ ] Define compatibility and migration rules for persisted adaptive models.
- [ ] Explore controlled model reset, rollback, and comparison workflows.
- [ ] Evaluate whether adaptive signals improve outcomes over a fixed baseline.
- [ ] Investigate adaptive retrieval only after a reliable evaluation protocol exists.

Adaptive behaviour should be measured against a baseline. More model updates do not necessarily mean better memory management.

## 4. Long-term and exploratory directions

The following are research directions, not commitments for a particular release.

### 4.1 Richer memory relationships

Explore explicit relationships between memories, including:

- source and derived-from relationships;
- temporal succession;
- contradiction and support;
- task and episode membership;
- procedural dependencies.

A graph or relationship layer should be introduced only when concrete use cases justify its storage, query, and consistency costs.

### 4.2 Controlled forgetting and unlearning

Explore mechanisms to:

- invalidate stale knowledge;
- remove or supersede derived memories;
- trace the impact of source-memory deletion;
- preserve audit history where appropriate;
- distinguish forgetting from archival and deletion.

A reliable unlearning system requires provenance and dependency semantics. It should not be implemented as indiscriminate deletion based only on age or low retrieval score.

### 4.3 Context- and decision-aware memory

Investigate whether retrieval can account for:

- the current task and subgoal;
- the agent's available actions;
- confidence and uncertainty;
- the cost of retrieving or using a memory;
- consequences of missing relevant information.

These signals require careful evaluation to avoid making retrieval harder to understand or debug.

### 4.4 Broader ecosystem support

Explore optional integrations and examples for agent frameworks, vector databases, embedding services, and observability platforms.

The core library should remain framework-agnostic. Integrations should be optional and should not impose unnecessary dependencies on users who do not need them.

## 5. Non-goals and architectural constraints

The roadmap should not move the project away from its core purpose without an explicit architectural discussion.

The following constraints guide future work:

1. **No mandatory agent framework.** The core package should not require one orchestration framework.
2. **No mandatory LLM provider.** Model calls should remain behind replaceable interfaces or application-level integrations.
3. **No assumption that all memory types decay identically.** Lifecycle policy should respect memory semantics.
4. **No conflation of persistence layers.** Durable adaptive state does not imply durable memory records.
5. **No unverified claims of self-improvement.** Adaptive changes need measurable evaluation.
6. **No silent destructive consolidation.** Consolidation should preserve provenance and keep application separate from generation.
7. **No roadmap item described as implemented prematurely.** A feature is complete only when code, tests, and documentation support the claim.

## 6. Release and completion criteria

A roadmap item should not be marked complete merely because an implementation exists locally.

Before marking an item complete, verify that:

- the implementation is present in the package;
- public behaviour is covered by tests;
- edge cases and failure modes are considered;
- documentation describes the actual behaviour;
- examples work with the supported Python version and declared dependencies;
- compatibility and migration implications are documented;
- the change has been reviewed and is included in the intended release.

For performance-sensitive changes, include reproducible benchmarks. For retrieval or adaptive-learning changes, include evaluation evidence rather than relying only on unit tests.

## 7. How to contribute

Before beginning a substantial roadmap item:

1. Check existing issues and pull requests for related work.
2. Open or join a discussion describing the problem.
3. Identify affected modules, interfaces, and data models.
4. Explain alternatives and architectural trade-offs.
5. Define acceptance criteria and tests.
6. Implement the smallest coherent change.
7. Update documentation and examples.
8. Run the relevant tests and quality checks.
9. Submit the change with a clear explanation of behaviour and compatibility impact.

A focused contribution with clear tests is generally easier to review and maintain than a broad change that combines unrelated roadmap items.

## 8. Roadmap maintenance

This document should evolve with the implementation.

- Move an item to **Implemented** only after its completion criteria are met.
- Split broad items into smaller tasks when implementation begins.
- Remove or revise items that no longer fit the project's direction.
- Record major changes in the design-decision documentation.
- Avoid adding speculative release dates without a realistic delivery plan.

The roadmap is a guide for prioritization and discussion. The source code, tests, release notes, and documented public API remain the authoritative references for what users can do today.
