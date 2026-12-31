"""Learn memory lifecycle priorities from application feedback.

Run from the repository root:
    python docs/examples/adaptive-memory.py

The example persists adaptive model state in:
    .memory_on_steroids/adaptive_state.json

The JSON file stores adaptive model parameters, not Memory records. The
ordinary memory records in this example use InMemoryStore and are recreated
each time the script runs.
"""

from datetime import UTC, datetime, timedelta
from uuid import UUID

from memory_on_steroids.adaptive.coordinator import AdaptiveLearningCoordinator
from memory_on_steroids.adaptive.features import AdaptiveFeatureExtractor
from memory_on_steroids.adaptive.learner import (
    AdaptiveLearner,
    AdaptiveLearningConfig,
)
from memory_on_steroids.adaptive.state.json import JSONAdaptiveStateStore
from memory_on_steroids.adaptive.strategy import AdaptiveStrategy
from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.lifecycle.engine import LifecycleEngine
from memory_on_steroids.models import AdaptiveFeedback, Memory
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import DecayStrategy, FeedbackSource, MemoryType

AGENT_ID = "example-agent"


def create_memories(now: datetime) -> list[Memory]:
    """Create episodic memories with different lifecycle characteristics."""

    return [
        Memory(
            content="The user successfully resolved a production database outage.",
            memory_type=MemoryType.EPISODIC,
            importance=0.95,
            access_count=8,
            last_accessed_at=now - timedelta(days=1),
            created_at=now - timedelta(days=12),
            source="incident_history",
        ),
        Memory(
            content="A deployment failed because an environment variable was missing.",
            memory_type=MemoryType.EPISODIC,
            importance=0.8,
            access_count=3,
            last_accessed_at=now - timedelta(days=8),
            created_at=now - timedelta(days=30),
            source="deployment_history",
        ),
        Memory(
            content="The user investigated a slow API response last quarter.",
            memory_type=MemoryType.EPISODIC,
            importance=0.55,
            access_count=1,
            last_accessed_at=now - timedelta(days=45),
            created_at=now - timedelta(days=100),
            source="performance_history",
        ),
        Memory(
            content="The user completed a Python automation project.",
            memory_type=MemoryType.EPISODIC,
            importance=0.75,
            access_count=5,
            last_accessed_at=now - timedelta(days=3),
            created_at=now - timedelta(days=20),
            source="project_history",
        ),
    ]


def main() -> None:
    now = datetime.now(UTC)

    # 1. Create and populate the ordinary memory store.
    memory_store = InMemoryStore()
    memories = create_memories(now)

    for memory in memories:
        memory_store.add(memory)

    # 2. Configure the learning components.
    # The state store persists model parameters by agent ID.
    state_store = JSONAdaptiveStateStore(
        ".memory_on_steroids/adaptive_state.json"
    )
    feature_extractor = AdaptiveFeatureExtractor()
    learner = AdaptiveLearner(
        config=AdaptiveLearningConfig(
            learning_rate=0.01,
            regularization=0.001,
            max_gradient_norm=1.0,
        )
    )

    coordinator = AdaptiveLearningCoordinator(
        learner=learner,
        feature_extractor=feature_extractor,
        state_store=state_store,
    )

    # 3. Supply feedback from actual application outcomes.
    # These labels are illustrative. In a real application, usefulness
    # should be based on observed outcomes, not arbitrary assumptions.
    feedback_labels = [
        (memories[0], 0.95, 0.95),
        (memories[1], 0.75, 0.85),
        (memories[2], 0.25, 0.80),
        (memories[3], 0.85, 0.90),
    ]

    print("Learning from feedback")
    print("----------------------")

    for memory, usefulness, confidence in feedback_labels:
        feedback = AdaptiveFeedback(
            memory_id=UUID(memory.id),
            usefulness=usefulness,
            confidence=confidence,
            source=FeedbackSource.TASK_OUTCOME,
            created_at=now,
        )

        updated_model = coordinator.learn(
            memory,
            feedback,
            agent_id=AGENT_ID,
            now=now,
            decay_rate=0.1,
        )

        print(
            f"Updated model after {updated_model.sample_count} feedback "
            f"observations; memory usefulness label={usefulness:.2f}"
        )

    # 4. Load the persisted model to confirm that state was saved.
    saved_model = state_store.load(AGENT_ID)
    if saved_model is None:
        raise RuntimeError("Expected adaptive model state was not saved.")

    print("\nPersisted adaptive model")
    print("------------------------")
    print(f"Agent: {AGENT_ID}")
    print(f"Samples: {saved_model.sample_count}")
    print(f"Weights: {saved_model.weights}")
    print(f"Bias: {saved_model.bias:.4f}")

    # 5. Connect adaptive state to lifecycle scoring.
    # The strategy uses its baseline model until sample_count reaches
    # min_samples. Set the threshold to 4 for this four-example demo.
    adaptive_strategy = AdaptiveStrategy(
        state_store=state_store,
        feature_extractor=feature_extractor,
        min_samples=4,
    )

    lifecycle_engine = LifecycleEngine(
        config=MemoryConfig(
            decay_strategy=DecayStrategy.ADAPTIVE,
            default_decay_rate=0.1,
            enable_decay=True,
        ),
        adaptive_strategy=adaptive_strategy,
    )

    # 6. Score the memories with the learned agent-specific model.
    print("\nAdaptive lifecycle scores")
    print("-------------------------")

    scores = lifecycle_engine.score_many(
        memories,
        now=now,
        agent_id=AGENT_ID,
    )

    for memory in memories:
        print(f"{scores[memory.id]:.4f}  {memory.content}")

    # 7. Use adaptive lifecycle ranking during retrieval.
    # No relevance ranker is configured here, so lifecycle ordering is the
    # ranking signal. Pass agent_id because adaptive scoring is agent-scoped.
    retrieval = RetrievalEngine(
        store=memory_store,
        lifecycle_engine=lifecycle_engine,
    )

    results = retrieval.retrieve(
        memory_type=MemoryType.EPISODIC,
        limit=4,
        now=now,
        agent_id=AGENT_ID,
    )

    print("\nRetrieved memories, ordered by adaptive lifecycle priority")
    print("----------------------------------------------------------")

    for position, memory in enumerate(results, start=1):
        print(
            f"{position}. score={scores[memory.id]:.4f} | "
            f"{memory.content}"
        )

    print(
        "\nAdaptive model state is saved separately from memory records at "
        ".memory_on_steroids/adaptive_state.json"
    )


if __name__ == "__main__":
    main()
