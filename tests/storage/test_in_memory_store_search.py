from datetime import UTC, datetime, timedelta

from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


def test_search_by_memory_type():
    store = InMemoryStore()

    episodic = Memory(
        content="Episodic memory",
        memory_type=MemoryType.EPISODIC,
    )
    semantic = Memory(
        content="Semantic memory",
        memory_type=MemoryType.SEMANTIC,
    )

    store.add(episodic)
    store.add(semantic)

    results = store.search(
        MemoryQuery(memory_type=MemoryType.EPISODIC)
    )

    assert [memory.id for memory in results] == [episodic.id]


def test_search_by_source():
    store = InMemoryStore()

    memory_a = Memory(
        content="Conversation memory",
        memory_type=MemoryType.EPISODIC,
        source="conversation",
    )
    memory_b = Memory(
        content="Profile memory",
        memory_type=MemoryType.EPISODIC,
        source="user_profile",
    )

    store.add(memory_a)
    store.add(memory_b)

    results = store.search(MemoryQuery(source="conversation"))

    assert [memory.id for memory in results] == [memory_a.id]


def test_search_by_metadata():
    store = InMemoryStore()

    memory_a = Memory(
        content="Python memory",
        memory_type=MemoryType.EPISODIC,
        metadata={"topic": "programming", "language": "Python"},
    )
    memory_b = Memory(
        content="Java memory",
        memory_type=MemoryType.EPISODIC,
        metadata={"topic": "programming", "language": "Java"},
    )

    store.add(memory_a)
    store.add(memory_b)

    results = store.search(
        MemoryQuery(metadata={"topic": "programming", "language": "Python"})
    )

    assert [memory.id for memory in results] == [memory_a.id]


def test_search_by_created_after():
    store = InMemoryStore()
    now = datetime.now(UTC)

    older = Memory(
        content="Older memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=10),
    )
    newer = Memory(
        content="Newer memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=2),
    )

    store.add(older)
    store.add(newer)

    results = store.search(
        MemoryQuery(created_after=now - timedelta(days=5))
    )

    assert [memory.id for memory in results] == [newer.id]


def test_search_by_created_before():
    store = InMemoryStore()
    now = datetime.now(UTC)

    older = Memory(
        content="Older memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=10),
    )
    newer = Memory(
        content="Newer memory",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=2),
    )

    store.add(older)
    store.add(newer)

    results = store.search(
        MemoryQuery(created_before=now - timedelta(days=5))
    )

    assert [memory.id for memory in results] == [older.id]


def test_search_combines_multiple_filters():
    store = InMemoryStore()
    now = datetime.now(UTC)

    matching = Memory(
        content="Matching memory",
        memory_type=MemoryType.EPISODIC,
        source="conversation",
        metadata={"topic": "AI"},
        created_at=now - timedelta(days=2),
    )

    wrong_source = Memory(
        content="Wrong source",
        memory_type=MemoryType.EPISODIC,
        source="user_profile",
        metadata={"topic": "AI"},
        created_at=now - timedelta(days=2),
    )

    wrong_metadata = Memory(
        content="Wrong metadata",
        memory_type=MemoryType.EPISODIC,
        source="conversation",
        metadata={"topic": "career"},
        created_at=now - timedelta(days=2),
    )

    store.add(matching)
    store.add(wrong_source)
    store.add(wrong_metadata)

    results = store.search(
        MemoryQuery(
            memory_type=MemoryType.EPISODIC,
            source="conversation",
            metadata={"topic": "AI"},
            created_after=now - timedelta(days=5),
        )
    )

    assert [memory.id for memory in results] == [matching.id]


def test_search_returns_empty_list_when_no_match():
    store = InMemoryStore()

    store.add(
        Memory(
            content="Python memory",
            memory_type=MemoryType.EPISODIC,
            source="conversation",
        )
    )

    results = store.search(
        MemoryQuery(source="nonexistent")
    )

    assert results == []