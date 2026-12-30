from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


def test_get_returns_independent_memory_copy():
    store = InMemoryStore()
    memory = Memory(
        content="Original content",
        memory_type=MemoryType.EPISODIC,
        metadata={"preferences": {"language": "Python"}},
    )

    store.add(memory)

    retrieved = store.get(memory.id)
    retrieved.content = "Modified content"
    retrieved.metadata["preferences"]["language"] = "Java"

    stored = store.get(memory.id)

    assert stored.content == "Original content"
    assert stored.metadata["preferences"]["language"] == "Python"


def test_list_returns_independent_memory_copies():
    store = InMemoryStore()
    memory = Memory(
        content="Original content",
        memory_type=MemoryType.EPISODIC,
    )

    store.add(memory)

    listed = store.list()
    listed[0].content = "Modified content"

    assert store.get(memory.id).content == "Original content"


def test_search_returns_independent_memory_copies():
    store = InMemoryStore()
    memory = Memory(
        content="Original content",
        memory_type=MemoryType.EPISODIC,
    )

    store.add(memory)

    results = store.search(
        MemoryQuery(memory_type=MemoryType.EPISODIC)
    )
    results[0].content = "Modified content"

    assert store.get(memory.id).content == "Original content"

def test_add_stores_independent_memory_copy():
    store = InMemoryStore()

    memory = Memory(
        content="Original content",
        memory_type=MemoryType.EPISODIC,
        metadata={"language": "Python"},
    )

    store.add(memory)

    # Mutate the original object after adding it.
    memory.content = "Modified content"
    memory.metadata["language"] = "Java"

    stored = store.get(memory.id)

    assert stored.content == "Original content"
    assert stored.metadata["language"] == "Python"

def test_update_stores_independent_memory_copy():
    store = InMemoryStore()

    memory = Memory(
        content="Original content",
        memory_type=MemoryType.EPISODIC,
    )

    store.add(memory)

    updated_memory = store.get(memory.id)
    updated_memory.update(
        content="Updated content",
        metadata={"language": "Python"},
    )

    store.update(updated_memory)

    # Mutate the object after updating the store.
    updated_memory.content = "Externally modified content"
    updated_memory.metadata["language"] = "Java"

    stored = store.get(memory.id)

    assert stored.content == "Updated content"
    assert stored.metadata["language"] == "Python"