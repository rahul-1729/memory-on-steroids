# Changelog

All notable changes to **Memory on Steroids** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Expanded documentation covering the project introduction, CoALA-inspired architecture, memory types, lifecycle, retrieval, storage, adaptive learning, evaluation, and agent integration.
- Added runnable examples for basic memory operations, retrieval, adaptive learning, and consolidation.

## [0.1.0] - Initial release

The first published release of Memory on Steroids, a modular, framework-agnostic memory-management library for AI agents, inspired by the CoALA cognitive architecture.

### Added

#### Memory models and categories
- Added the `Memory` data model with content, memory type, importance, timestamps, access count, optional decay rate, source, and metadata.
- Added the four memory categories: working, episodic, semantic, and procedural.
- Added `MemoryQuery` for structured memory filtering.

#### Storage
- Added the `MemoryStore` abstract interface for memory-record storage.
- Added `InMemoryStore` with add, get, update, delete, list, and search operations.
- Added defensive-copy behaviour to the in-memory store so callers do not silently mutate stored records through returned objects.

#### Retrieval and ranking
- Added `RetrievalEngine` to coordinate candidate filtering, ranking, lifecycle scoring, rank fusion, and result pagination.
- Added `BM25Ranker` for lexical retrieval.
- Added `SemanticRanker` and the `EmbeddingProvider` extension point for application-supplied semantic embeddings.
- Added weighted Reciprocal Rank Fusion through `RankFusion`.
- Added support for combining multiple rankers and configuring their fusion weights.

#### Memory lifecycle
- Added `LifecycleEngine` and configurable lifecycle scoring.
- Added exponential and hybrid lifecycle strategies.
- Added adaptive lifecycle strategy integration through an injected adaptive strategy.
- Added per-memory decay-rate overrides and a configuration option to disable decay.
- Added persistent-by-default lifecycle treatment for semantic and procedural memories when no per-memory decay rate is specified.

#### Adaptive learning
- Added adaptive feedback and adaptive-model data structures.
- Added feature extraction and an online logistic-regression learner for feedback-driven lifecycle adaptation.
- Added `AdaptiveLearningCoordinator` to connect feedback, feature extraction, learning, and adaptive-state persistence.
- Added adaptive-state store interfaces and in-memory, JSON, and SQLite implementations.
- Added adaptive lifecycle cold-start handling through a configurable minimum sample count.

#### Memory consolidation
- Added candidate selection and an optional mechanism for excluding memories already represented in previous consolidations.
- Added similarity and grouping extension points.
- Added `ThresholdMemoryGrouper` for threshold-based grouping using connected components.
- Added the `ConsolidationProvider` abstraction and `ConsolidationEngine` orchestration.
- Added consolidation-result validation, including source-memory accounting.
- Added `ConsolidationApplier` to create semantic memories with source-memory provenance.
- Added idempotent application for an already-applied source-memory set.

#### Evaluation
- Added evaluation case and dataset models.
- Added `RetrievalEvaluator` for evaluating retrieval results against labelled relevant-memory IDs.
- Added Precision@K, Recall@K, NDCG@K, and reciprocal-rank metrics.

#### Observability
- Added observability event models, observer interfaces, and an event emitter for instrumenting supported memory operations.

#### Packaging and developer support
- Added Python 3.12+ package metadata and the `memory_on_steroids` import package.
- Added a `py.typed` marker to indicate the package provides typing information.
- Added the project documentation, examples, and development tooling configuration.

### Scope and limitations

This initial release deliberately provides extension points rather than prescribing external infrastructure:

- Ordinary memory records are stored by the included `InMemoryStore`. It does not persist records across process restarts.
- JSON and SQLite persistence apply to adaptive-learning state, not to ordinary memory records.
- Semantic retrieval requires an application-provided `EmbeddingProvider`; no concrete embedding model is bundled.
- Consolidation requires an application-provided `ConsolidationProvider`; no LLM client or built-in LLM consolidation implementation is bundled.
- The package does not include an agent executor, conversation-memory extraction pipeline, or a specific agent-framework integration.
- Applications remain responsible for policies such as authorization, tenant isolation, consent, retention, and deletion.

---

For unreleased changes, add a new `## [Unreleased]` section above the release history and group changes under `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, or `Security` as appropriate.
