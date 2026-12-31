"""Compare lexical, semantic, and hybrid memory retrieval.

Run from the repository root:
    python docs/examples/retrieval.py

The TinyConceptEmbeddingProvider below is a deterministic teaching example.
It maps a few explicitly defined word groups to hand-written dimensions. It
is NOT a production embedding model and does not demonstrate general-purpose
semantic understanding. Replace it with a real EmbeddingProvider for actual
semantic retrieval.
"""

import re
from datetime import UTC, datetime, timedelta

from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.bm25 import BM25Ranker
from memory_on_steroids.retrieval.embedding import EmbeddingProvider
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.retrieval.fusion import RankFusion
from memory_on_steroids.retrieval.semantic import SemanticRanker
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import DecayStrategy, MemoryType


class TinyConceptEmbeddingProvider(EmbeddingProvider):
    """Small deterministic provider for illustrating the embedding contract.

    Each dimension represents a manually defined concept group. Words in the
    same group activate the same dimension. Real embedding models learn much
    richer representations and should be used in production.
    """

    CONCEPT_GROUPS = (
        {"database", "postgres", "postgresql", "sql", "storage"},
        {"deployment", "release", "production", "shipping"},
        {"latency", "timeout", "slow", "performance"},
        {"python", "backend", "automation", "service"},
        {"security", "authentication", "credentials", "access"},
    )

    def embed(self, content: str) -> list[float]:
        tokens = set(re.findall(r"\w+", content.lower()))
        return [
            float(len(tokens.intersection(group)))
            for group in self.CONCEPT_GROUPS
        ]

    def embed_many(self, contents: list[str]) -> list[list[float]]:
        # Preserve input order. SemanticRanker associates each returned vector
        # with the memory at the same position in the input list.
        return [self.embed(content) for content in contents]


def create_memories(now: datetime) -> list[Memory]:
    """Create a small dataset with controlled timestamps for the demo."""

    return [
        Memory(
            content=(
                "The production PostgreSQL database experienced high latency "
                "during the API request."
            ),
            memory_type=MemoryType.EPISODIC,
            importance=0.9,
            source="incident_report",
            metadata={"topic": "database", "environment": "production"},
            created_at=now - timedelta(days=18),
            last_accessed_at=now - timedelta(days=2),
            access_count=7,
        ),
        Memory(
            content=(
                "The deployment failed because the production database "
                "credentials were not configured."
            ),
            memory_type=MemoryType.EPISODIC,
            importance=0.8,
            source="deployment_history",
            metadata={"topic": "deployment", "environment": "production"},
            created_at=now - timedelta(days=35),
            last_accessed_at=now - timedelta(days=20),
            access_count=2,
        ),
        Memory(
            content=(
                "Use PostgreSQL as the primary relational database for "
                "the backend service."
            ),
            memory_type=MemoryType.SEMANTIC,
            importance=0.95,
            source="architecture_notes",
            metadata={"topic": "database"},
            created_at=now - timedelta(days=90),
        ),
        Memory(
            content=(
                "Before releasing a backend service, verify credentials, "
                "environment variables, and database connectivity."
            ),
            memory_type=MemoryType.PROCEDURAL,
            importance=0.9,
            source="release_runbook",
            metadata={"topic": "deployment"},
            created_at=now - timedelta(days=60),
        ),
        Memory(
            content=(
                "The Python automation service generates a weekly analytics "
                "report for the operations team."
            ),
            memory_type=MemoryType.SEMANTIC,
            importance=0.65,
            source="service_documentation",
            metadata={"topic": "automation"},
            created_at=now - timedelta(days=12),
        ),
    ]


def print_results(title: str, results: list[Memory]) -> None:
    print(f"\n{title}")
    print("-" * len(title))

    for position, memory in enumerate(results, start=1):
        print(
            f"{position}. [{memory.memory_type.value}] "
            f"{memory.content}"
        )


def main() -> None:
    now = datetime.now(UTC)

    # 1. Store the example memories.
    store = InMemoryStore()
    for memory in create_memories(now):
        store.add(memory)

    query = "database performance issue"

    # 2. Lexical retrieval: BM25 ranks by query-term statistics.
    bm25_engine = RetrievalEngine(
        store=store,
        ranker=BM25Ranker(),
    )
    bm25_results = bm25_engine.retrieve(
        query=query,
        limit=5,
    )
    print_results("BM25 lexical ranking", bm25_results)

    # 3. Semantic retrieval: this demo provider uses manually defined
    # concept groups. Replace it with a real model-backed provider in
    # production.
    embedding_provider = TinyConceptEmbeddingProvider()
    semantic_ranker = SemanticRanker(
        embedding_provider=embedding_provider,
    )
    semantic_engine = RetrievalEngine(
        store=store,
        ranker=semantic_ranker,
    )
    semantic_results = semantic_engine.retrieve(
        query=query,
        limit=5,
    )
    print_results("Semantic ranking (toy provider)", semantic_results)

    # 4. Hybrid retrieval: combine lexical, semantic, and lifecycle rankings.
    lifecycle = LifecycleEngine(
        config=MemoryConfig(
            decay_strategy=DecayStrategy.HYBRID,
            default_decay_rate=0.1,
            enable_decay=True,
        )
    )

    hybrid_engine = RetrievalEngine(
        store=store,
        rankers=[
            BM25Ranker(),
            semantic_ranker,
        ],
        lifecycle_engine=lifecycle,
        rank_fusion=RankFusion(k=60),
        # One weight for BM25, one for semantic, one for lifecycle.
        ranking_weights=[1.0, 1.0, 0.5],
    )

    hybrid_results = hybrid_engine.retrieve(
        query=query,
        limit=5,
        now=now,  # Fixed timestamp makes this run reproducible.
    )
    print_results("Hybrid ranking: BM25 + semantic + lifecycle", hybrid_results)

    # 5. Structured filters are applied before ranking. This example
    # restricts candidates to production-related episodic memories.
    filtered_results = hybrid_engine.retrieve(
        query=query,
        memory_type=MemoryType.EPISODIC,
        metadata={"environment": "production"},
        limit=5,
        now=now,
    )
    print_results("Filtered hybrid ranking", filtered_results)

    # 6. Pagination is applied after ranking and fusion.
    second_page = hybrid_engine.retrieve(
        query=query,
        limit=2,
        offset=2,
        now=now,
    )
    print_results("Hybrid ranking: second page", second_page)


if __name__ == "__main__":
    main()
