"""Basic memory operations with Memory on Steroids.

Run:
    python docs/examples/basic-memory.py

This example uses the built-in InMemoryStore. Records remain in process
memory and are not persisted across application restarts.
"""

from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


def main() -> None:
    # 1. Create a store. It manages Memory records for this process.
    store = InMemoryStore()

    # 2. Create memories from different cognitive categories.
    memories = [
        Memory(
            content="The user prefers Python for backend development.",
            memory_type=MemoryType.SEMANTIC,
            importance=0.9,
            source="user_profile",
            metadata={"topic": "programming"},
        ),
        Memory(
            content="The API deployment failed because DATABASE_URL was missing.",
            memory_type=MemoryType.EPISODIC,
            importance=0.8,
            source="deployment_history",
            metadata={"topic": "deployment", "environment": "production"},
        ),
        Memory(
            content="Before deployment, verify required environment variables.",
            memory_type=MemoryType.PROCEDURAL,
            importance=0.85,
            source="deployment_runbook",
            metadata={"topic": "deployment"},
        ),
        Memory(
            content="The current task is to prepare the release checklist.",
            memory_type=MemoryType.WORKING,
            importance=0.7,
            source="active_task",
            metadata={"topic": "release"},
        ),
    ]

    for memory in memories:
        store.add(memory)

    print(f"Stored {len(store.list())} memories.")

    # 3. Retrieve a memory by its generated ID.
    memory_id = memories[0].id
    retrieved = store.get(memory_id)

    if retrieved is None:
        raise RuntimeError("Expected memory was not found.")

    print("\nRetrieved by ID:")
    print(f"  Type: {retrieved.memory_type.value}")
    print(f"  Content: {retrieved.content}")

    # 4. Search using structured filters.
    # InMemoryStore applies type, source, metadata, and time filters.
    # It does not perform full-text matching on MemoryQuery.query.
    deployment_memories = store.search(
        MemoryQuery(
            memory_type=MemoryType.EPISODIC,
            metadata={"topic": "deployment"},
        )
    )

    print("\nDeployment episodes:")
    for memory in deployment_memories:
        print(f"  - {memory.content}")

    # 5. Update a record safely.
    # InMemoryStore returns defensive copies, so explicitly call update()
    # to persist changes to the stored record.
    profile = store.get(memory_id)
    if profile is None:
        raise RuntimeError("Profile memory disappeared before update.")

    profile.update(
        content="The user prefers Python for backend services and automation.",
        metadata={
            "topic": "programming",
            "preference": "Python",
        },
    )
    store.update(profile)

    updated = store.get(memory_id)
    if updated is None:
        raise RuntimeError("Updated memory was not found.")

    print("\nUpdated memory:")
    print(f"  Content: {updated.content}")
    print(f"  Metadata: {updated.metadata}")

    # 6. Record an access on the retrieved copy and persist it.
    updated.record_access()
    store.update(updated)

    accessed = store.get(memory_id)
    assert accessed is not None
    print("\nAccess tracking:")
    print(f"  Access count: {accessed.access_count}")

    # 7. Delete a memory. delete() returns whether a record existed.
    deleted = store.delete(memories[3].id)
    print(f"\nWorking memory deleted: {deleted}")
    print(f"Remaining memories: {len(store.list())}")


if __name__ == "__main__":
    main()
