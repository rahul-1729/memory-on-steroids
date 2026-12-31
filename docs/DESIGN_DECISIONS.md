# Design Decisions

This document records the principles and decisions that guide the architecture and evolution of **Memory on Steroids**.

It is intended for maintainers and contributors who need to understand not only what the project does, but why its boundaries and behaviours are designed the way they are.

The decisions below describe the current direction of the project. They do not imply that every proposed capability is already implemented. For exact runtime behaviour, the source code and tests are authoritative.

## 1. How to use this document

Use this document when proposing a change that affects:

- public interfaces or compatibility;
- memory representation or memory-type semantics;
- storage and persistence;
- retrieval, ranking, or lifecycle scoring;
- adaptive learning;
- consolidation and provenance;
- dependencies, integrations, or package scope.

A proposal that changes an existing decision should explain:

1. **Problem:** What limitation or user need motivates the change?
2. **Decision:** What behaviour or architectural boundary should change?
3. **Alternatives:** What other approaches were considered?
4. **Trade-offs:** What complexity, performance, reliability, or usability costs follow?
5. **Compatibility:** Does the change affect existing users, stored data, or public APIs?
6. **Validation:** Which unit tests, integration tests, benchmarks, or evaluations will demonstrate correctness?

Do not change an architectural boundary only to make one implementation easier. First consider whether the requirement belongs in the core library, an optional adapter, or the application using the library.

## 2. Framework independence

**Decision:** Keep the core library independent of any particular LLM provider, vector database, or agent framework.

**Rationale:** Memory management is a reusable capability. An application should be able to use the library with different models, orchestration frameworks, and infrastructure without adopting a specific vendor ecosystem.

**Current implications:**

- The package does not provide an agent executor or tool-calling runtime.
- It does not require LangChain, LlamaIndex, Semantic Kernel, or another agent framework.
- It does not bundle a concrete embedding model or embedding service.
- Interfaces such as `MemoryRanker`, `EmbeddingProvider`, and `ConsolidationProvider` define integration boundaries.
- Applications are responsible for adapting their framework's data and execution flow to these interfaces.

**Trade-off:** Framework independence means the core package cannot offer every integration as a built-in feature. Some setup and adapter code belongs to the application or to optional integration packages.

**Guidance:** Keep provider-specific imports out of core modules. If an integration requires a substantial third-party dependency, prefer an optional extra or a separate adapter package over making that dependency mandatory.

## 3. Preserve distinct memory types

**Decision:** Preserve the conceptual distinction between working, episodic, semantic, and procedural memory.

**Rationale:** These categories represent different kinds of information and serve different cognitive and operational purposes. Treating every record as an undifferentiated text chunk makes it difficult to apply suitable retrieval, retention, and update policies.

| Memory type | Intended role | Lifecycle consideration |
|---|---|---|
| Working | Information currently relevant to an active task | Often task-scoped and short-lived |
| Episodic | Records of events and experiences | Recency and context can matter |
| Semantic | Generalized facts and concepts | Should not become less useful solely because time passes |
| Procedural | Skills, methods, and reusable instructions | Should remain usable while valid, but be revised when conditions change |

The table describes the conceptual model. It is not a claim that the current package implements a complete cognitive memory system or automatically classifies content into these categories.

**Current implication:** `Memory` carries a `MemoryType`, and lifecycle and retrieval components can use that classification. Applications remain responsible for assigning an appropriate type.

**Guidance:** New features that affect retrieval, retention, or lifecycle scoring should state how each memory type is treated. Avoid silently applying one policy to all types.

## 4. Keep memory storage behind an interface

**Decision:** Keep ordinary memory-record storage behind the `MemoryStore` abstraction.

**Rationale:** Retrieval and other memory-management components should depend on a stable contract rather than on a particular database implementation.

**Current implementation:** `InMemoryStore` is the built-in memory-record backend. It provides add, get, update, delete, list, and filtered search operations. It is an in-process store and does not persist memory records across application restarts.

**Implications for custom backends:**

- Implement the `MemoryStore` interface.
- Preserve the documented return and error semantics.
- Return independent memory objects where the interface's defensive-copy expectations require it.
- Define transaction, concurrency, and durability behaviour explicitly.
- Test filtering and missing-record behaviour, not only successful insertion and retrieval.

**Trade-off:** An abstraction can constrain backend-specific features. Keep database-specific query capabilities behind the backend boundary or expose them through an explicitly designed extension, rather than leaking backend details into the core retrieval engine.

## 5. Separate memory-record persistence from adaptive-state persistence

**Decision:** Treat memory-record storage and adaptive-model-state storage as separate responsibilities.

**Rationale:** Memory records and learned lifecycle parameters are different kinds of data. They have different schemas, update patterns, durability needs, and ownership boundaries.

**Current implementation:**

- `MemoryStore` is responsible for ordinary memory records. The built-in `InMemoryStore` is not durable.
- `AdaptiveStateStore` is responsible for adaptive model state.
- The package includes in-memory, JSON, and SQLite implementations of adaptive-state storage.

**Important boundary:** JSON and SQLite adaptive-state backends do not make `InMemoryStore` memory records persistent. An application that needs durable memory records must provide or implement a persistent `MemoryStore` backend.

**Guidance:** Keep the two interfaces separate unless a concrete use case demonstrates that combining them provides a meaningful benefit without coupling unrelated responsibilities.

## 6. Do not apply universal time-based decay

**Decision:** Do not assume that every memory should lose priority merely because time has passed.

**Rationale:** Age is not equivalent to irrelevance, invalidity, or low utility. A recent event may be unimportant, while an older fact or procedure may remain essential.

**Design implications:**

- Working memory may be scoped to an active task or session.
- Episodic retrieval may consider recency alongside importance and context.
- Semantic knowledge should remain stable unless evidence warrants an update.
- Validated procedural knowledge should remain reusable unless execution evidence or environmental changes justify revision.

**Current implementation boundary:** The lifecycle engine treats semantic and procedural memories as persistent by default when no per-memory `decay_rate` is supplied. A memory-level decay rate can override the configured default. This is a specific lifecycle policy, not a complete implementation of every memory-type behaviour described above.

**Trade-off:** Persistent-by-default knowledge avoids arbitrary forgetting, but it does not solve stale or contradictory knowledge. Correction, supersession, validation, and unlearning remain important design problems.

## 7. Stable knowledge must remain updateable

**Decision:** Stable-by-default does not mean immutable.

**Rationale:** Semantic facts can become outdated. Procedures can stop working when tools, APIs, policies, or environments change. A system that never revises stable knowledge will accumulate stale information.

**Preferred direction:**

- Update knowledge when supported by stronger evidence.
- Preserve the reason and provenance for important changes.
- Represent supersession where historical context matters.
- Avoid deleting source experiences merely because a derived memory was created.
- Consider versioning or explicit invalidation when a procedure changes materially.

These are design principles. They should not be represented as fully implemented versioning or dependency-aware unlearning unless the relevant mechanisms exist in the code.

## 8. Make consolidation evidence-driven

**Decision:** Do not automatically promote every repeated episode into semantic knowledge or procedural memory.

**Rationale:** Repetition does not establish correctness, causality, or general applicability. Repeated observations can be correlated, duplicated, biased, or tied to one context.

**Current implementation:** Consolidation is structured as a pipeline with candidate selection, grouping, a provider that produces consolidated content, validation of source references, and a separate application step. The engine does not itself supply an LLM-based consolidation provider.

**Implications:**

- Candidate selection and grouping should be independently testable.
- A consolidation provider should be replaceable.
- Consolidated results should identify their source memory IDs.
- The engine should validate that the provider's result corresponds to the selected source group.
- Applying a result should remain separate from generating it.

**Trade-off:** Separating generation from application adds an explicit step, but it prevents the consolidation engine from silently mutating storage and makes the workflow easier to inspect and test.

## 9. Preserve provenance for derived knowledge

**Decision:** Preserve links to source experiences when the data model supports them.

**Rationale:** Provenance helps users inspect why a memory exists, audit consolidation, correct derived knowledge, and reason about the effects of removing or revising source information.

**Current implementation:** `ConsolidationResult` carries source memory IDs. `ConsolidationApplier` stores these IDs and the confidence value in consolidation metadata on the created memory. It does not delete the original source memories.

**Current limitations:**

- Provenance is represented through metadata rather than a dedicated graph or relational dependency model.
- The applier's idempotency check is based on the exact set of source IDs.
- The current implementation does not provide a complete dependency-aware unlearning system.

**Guidance:** Do not discard source IDs during consolidation. If provenance representation changes, provide a migration and explain how existing metadata will be interpreted.

## 10. Adaptive learning must be measurable and bounded

**Decision:** Adaptive behaviour should be testable, bounded, and evaluated. A model-generated claim that the system has improved is not evidence of improvement.

**Rationale:** Online learning can amplify noisy feedback, overfit to a narrow workload, or shift behaviour in an undesirable direction.

**Current implementation:** Adaptive learning updates lifecycle-model parameters from application-supplied feedback. The application supplies feedback; the package does not independently know whether a retrieved memory was useful.

**Implications:**

- Validate feedback values and timestamps.
- Keep feature extraction explicit and testable.
- Bound or validate learned parameters where the algorithm requires it.
- Preserve a baseline behaviour while insufficient training data is available.
- Keep adaptive state persistence separate from memory-record persistence.
- Evaluate changes against representative retrieval or lifecycle workloads.

**Important distinction:** Lifecycle priority is not the same as query relevance. Adaptive lifecycle scoring should not be described as a learned semantic retrieval score.

**Guidance:** Add tests for invalid feedback, insufficient samples, persistence round-trips, and deterministic behaviour where applicable. Use evaluation datasets or benchmarks before claiming a quality improvement.

## 11. Keep retrieval stages composable

**Decision:** Keep filtering, ranking, rank fusion, and pagination as distinguishable stages.

**Rationale:** These stages solve different problems. Filtering narrows the candidate set; rankers order candidates according to signals; fusion combines rankings; pagination selects the requested result window.

**Current implementation:** `RetrievalEngine` obtains filtered candidates from the store, runs configured rankers, optionally includes lifecycle ranking, combines rankings through `RankFusion`, and applies offset and limit after fusion.

**Implications:**

- A ranker should implement the `MemoryRanker` contract rather than take ownership of storage.
- An embedding provider should remain separate from the semantic ranker.
- Rank fusion should not assume a specific ranking algorithm.
- Storage-level filtering and retrieval-level pagination should not be conflated.

**Trade-off:** A multi-stage pipeline introduces configuration and composition choices. In return, each stage can be tested, replaced, and tuned independently.

## 12. Treat rank fusion as a combination mechanism, not a relevance guarantee

**Decision:** Keep rank fusion independent of the meaning and implementation of individual rankers.

**Rationale:** Lexical, semantic, lifecycle, and future ranking signals may produce different score scales. Reciprocal Rank Fusion combines rank positions rather than assuming raw scores are directly comparable.

**Current implementation:** `RankFusion` uses weighted reciprocal rank fusion. Weights control the contribution of each ranking list; they do not guarantee that the resulting order is optimal for a particular application.

**Guidance:**

- Validate ranking inputs and weight counts.
- Test ranker ordering independently from fusion.
- Tune weights using representative evaluation data.
- Avoid describing a configured weight as a probability or confidence unless its semantics explicitly support that interpretation.

## 13. Keep observability non-invasive

**Decision:** Observability should make internal operations inspectable without becoming a mandatory dependency on a monitoring vendor.

**Rationale:** Applications have different logging, tracing, and telemetry stacks. A small observer interface allows integration without forcing one ecosystem on all users.

**Current implementation:** The event-emitter abstraction dispatches observability events to registered observers. Observer exceptions are caught and logged so that an observer failure does not ordinarily interrupt the operation being observed.

**Guidance:**

- Keep event payloads explicit and stable.
- Avoid putting secrets or unnecessary personal data in events.
- Do not make core functionality depend on a particular telemetry backend.
- Test that observer failures do not unexpectedly break the primary operation.

## 14. Keep dependencies justified

**Decision:** Add mandatory dependencies only when they are necessary for core functionality and provide sufficient value.

**Rationale:** A lightweight, framework-agnostic package is easier to install, audit, deploy, and integrate.

**Implications:**

- Prefer standard-library functionality when it is adequate.
- Keep model providers, vector databases, and framework integrations optional.
- Document why a new runtime dependency is required.
- Consider installation size, platform compatibility, and maintenance burden.

A dependency should not be added merely to simplify an internal implementation if it substantially expands the package's installation footprint.

## 15. Treat public APIs as compatibility-sensitive

**Decision:** Treat documented public interfaces as compatibility-sensitive.

**Rationale:** Downstream applications may depend on the package's classes, method signatures, validation behaviour, and documented semantics.

**Implications:**

- Prefer additive changes where practical.
- Avoid changing parameter meaning without changing the API contract and documentation.
- Treat return types and exception behaviour as part of the contract.
- Add tests for public behaviour, not only private implementation details.
- Document breaking changes and migration steps.
- Follow appropriate semantic-versioning expectations when releasing.

Internal refactoring is acceptable when it preserves externally observable behaviour.

## 16. Distinguish implementation from roadmap

**Decision:** Clearly distinguish implemented functionality, current limitations, and proposed future work.

**Rationale:** Users and contributors need an accurate understanding of what the installed package supports.

**Implications:**

- Describe only implemented behaviour as available functionality.
- Label research directions and roadmap items as proposals.
- Do not imply that an interface has a built-in provider merely because the interface exists.
- Do not imply durable memory storage when only adaptive-state persistence is available.
- Keep documentation synchronized with source code and tests.

When documentation and implementation disagree, investigate the discrepancy. Do not silently rewrite the documentation to match an assumption or treat a roadmap statement as proof of implementation.

## 17. Testing expectations for architectural changes

Architectural changes should include tests at the level where the behaviour is observable.

| Change area | Minimum validation |
|---|---|
| Memory model | Field validation, timestamp rules, update semantics |
| Storage backend | CRUD, missing IDs, filtering, copy/aliasing behaviour |
| Ranker | Empty input, deterministic ordering, invalid inputs, edge cases |
| Rank fusion | Weight validation, duplicate IDs, stable score ordering |
| Lifecycle | Strategy formulas, disabled decay, memory-type policy, timestamps |
| Adaptive learning | Feedback validation, feature values, update behaviour, state round-trip |
| Consolidation | Candidate coverage, source-ID validation, idempotency, provenance |
| Evaluation | Metric edge cases and aggregation behaviour |
| Observability | Event dispatch and observer failure isolation |

For changes that affect ranking or adaptive behaviour, unit tests alone may not demonstrate user-visible quality. Add representative evaluation cases or benchmarks where appropriate.

## 18. Suggested format for future decisions

For a substantial new architectural decision, add a dated entry using this format:

```markdown
## ADR-NNN: Short decision title

- **Status:** Proposed | Accepted | Superseded | Deprecated
- **Date:** YYYY-MM-DD
- **Owners:** [maintainer or team]

### Context

Describe the problem and constraints.

### Decision

State the chosen approach precisely.

### Alternatives considered

Describe realistic alternatives and why they were not selected.

### Consequences

List benefits, costs, risks, and migration implications.

### Validation

Describe tests, benchmarks, or operational evidence required.
```

Use this format for decisions that materially affect architecture or compatibility. Small implementation choices do not need a formal ADR.

## 19. Summary of current architectural commitments

The project's current direction can be summarized as follows:

1. Keep the core memory-management library framework-agnostic.
2. Preserve distinct memory types and make lifecycle policy explicit.
3. Keep memory-record storage behind `MemoryStore`.
4. Keep adaptive-state persistence separate from memory-record persistence.
5. Avoid universal time-based decay.
6. Keep stable knowledge updateable when evidence changes.
7. Make consolidation modular and preserve source provenance.
8. Keep adaptive learning bounded, inspectable, and measurable.
9. Separate retrieval filtering, ranking, fusion, and pagination.
10. Keep observability vendor-neutral and non-invasive.
11. Protect documented public interfaces.
12. State implementation status and limitations accurately.

These commitments are intended to guide evolution, not prevent change. A well-supported proposal may revise any decision when it explains the problem, alternatives, trade-offs, compatibility impact, and validation plan.
