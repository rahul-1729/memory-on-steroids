import pytest

from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType

def test_create_episodic_memory():
    memory = Memory(
        content="Rahul is co-founder of OGcollege",
        memory_type = MemoryType.EPISODIC,
        source="conversation"
    )

    assert memory.content == "Rahul is co-founder of OGcollege"
    assert memory.memory_type == MemoryType.EPISODIC
    assert memory.source == "conversation"
    assert memory.id is not None

def test_memory_rejects_empty_content():
    with pytest.raises(ValueError):
        Memory(
            content="",
            memory_type=MemoryType.WORKING,
        )

def test_memory_rejects_invalid_memory_type():
    with pytest.raises(TypeError):
        Memory(
            content="Rahul did his bachelors from IIIT Ranchi",
            memory_type="episodic",
        )

def test_each__memory_has_unique_id():
    memory1=Memory(
        content ="Rahul is an Engineer",
        memory_type=MemoryType.EPISODIC,
    )

    memory2 = Memory(
        content="Rahul is also an Entrepreneur",
        memory_type=MemoryType.EPISODIC,

    )

    assert memory1.id != memory2.id