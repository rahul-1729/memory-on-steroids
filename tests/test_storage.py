import pytest

from memory_on_steroids.models import Memory
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


def create_memory(content: str="This is Test memory")->Memory:
    return Memory(
        content=content,
        memory_type=MemoryType.EPISODIC,
    )

def test_add_and_get_memory():
    store = InMemoryStore()
    memory = create_memory()

    store.add(memory)

    retrieved = store.get(memory.id)

    assert memory == retrieved

def test_add_duplicate_memory_raises_error():
    store = InMemoryStore()
    memory= create_memory()

    store.add(memory)

    with pytest.raises(ValueError):
        store.add(memory)

def test_update_memory():
    store = InMemoryStore()
    memory = create_memory()

    store.add(memory)

    memory.content = "This is updated memory"
    store.update(memory)

    assert store.get(memory.id).content == "This is updated memory"




def test_update_nonexistent_memory_raises_error():
    store = InMemoryStore()
    memory = create_memory()

    with pytest.raises(KeyError):
        store.update(memory)

def test_delete_memory():
    store = InMemoryStore()
    memory = create_memory()

    store.add(memory)

    assert store.delete(memory.id) is True
    assert store.get(memory.id) is None


def test_delete_nonexistent_memory():
    store = InMemoryStore()

    assert store.delete("nonexistent-id") is False

def test_list_memories():
    store = InMemoryStore()

    memory1 = create_memory()
    memory2 = create_memory()

    store.add(memory1)
    store.add(memory2)

    memories=store.list()

    assert len(memories)==2
    assert memory1 in memories
    assert memory2 in memories



