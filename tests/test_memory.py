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


def test_update_memory_content():
    memory = Memory(
        content="Original Information",
        memory_type=MemoryType.EPISODIC
    )

    memory.update(content="Updated Information")

    assert memory.content =="Updated Information"


def test_update_memory_metadata():
    memory=Memory(
        content="I prefer writing code in Python",
        memory_type=MemoryType.EPISODIC,
        metadata={"topic": "Programming"}
    )

    memory.update(metadata={"language":"Python"})

    assert memory.metadata == {"language":"Python"}


def test_update_memory_source():
    memory=Memory(
        content="I got this information from Wikipedia.",
        memory_type=MemoryType.EPISODIC,
        source="Wikipedia"

    )

    memory.update(source="Internet")

    assert memory.source == "Internet"

def test_update_refreshes_updated_at():
    memory=Memory(
        content="Snape disliked Harry Potter.",
        memory_type=MemoryType.EPISODIC,
    )

    previous_updated_at = memory.updated_at

    memory.update(content="Snape was protecting Harry Potter.")

    assert previous_updated_at <= memory.updated_at

def test_update_rejects_empty_content():
    memory=Memory(
        content="Ron was Harry's best friend",
        memory_type=MemoryType.EPISODIC
    )

    with pytest.raises(ValueError):
        memory.update(content="   ")

    assert memory.content == "Ron was Harry's best friend"

def test_update_rejects_non_string_content():
    memory=Memory(
        content="Diagon Alley is mysterious place.",
        memory_type= MemoryType.EPISODIC
    )

    with pytest.raises(TypeError):
        memory.update(123)

    assert memory.content == "Diagon Alley is mysterious place."

def test_update_rejects_invalid_source():
    memory=Memory(
            content="Diagon Alley is mysterious place.",
            memory_type= MemoryType.EPISODIC,
            source = "Wikipedia"
        )

    with pytest.raises(TypeError):
        memory.update(source=123)

    assert memory.source == "Wikipedia"
