from datetime import UTC, datetime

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

def test_default_lifecycle_values():
    memory = Memory(
        content="check the default values?",
        memory_type=MemoryType.EPISODIC
    )

    assert memory.importance ==0.5
    assert memory.access_count ==0
    assert memory.last_accessed_at is None
    assert memory.decay_rate is None

@pytest.mark.parametrize("value",[0.0,0.5,1.0])
def test_importance_value_range(value):
    memory=Memory(
        content="Test the memory importance",
        memory_type = MemoryType.SEMANTIC,
        importance=value
    )

    assert memory.importance == value

@pytest.mark.parametrize("value",[-0.1,-0.5,1.5])
def test_invalid_importance_values(value):

    with pytest.raises(ValueError):
        Memory(
            content="Test the memory importance",
            memory_type = MemoryType.SEMANTIC,
            importance=value
        )

@pytest.mark.parametrize("value",[float("inf"),float("-inf"),float("nan")])
def test_extreme_importance(value):
    with pytest.raises(ValueError):
        Memory(
            content="testing extreme values",
            memory_type=MemoryType.SEMANTIC,
            importance=value
        )


    
@pytest.mark.parametrize("value",[True,False])
def test_boolean_importance_rejection(value):

    with pytest.raises(TypeError):
        Memory(
                content="Test the memory importance",
                memory_type = MemoryType.SEMANTIC,
                importance=value
            )

     

def test_negative_access_count():
    with pytest.raises(ValueError):
        Memory(
            content="This to negative access count",
            memory_type=MemoryType.EPISODIC,
            access_count=-1
        )

@pytest.mark.parametrize("value",[0,1,10])
def test_non_negative_access_count(value):
    memory = Memory(
                content="This to negative access count",
                memory_type=MemoryType.EPISODIC,
                access_count=value
            )

    assert memory.access_count == value

@pytest.mark.parametrize("value",[0.1,1.5,10.2])
def test_invalid_access_count(value):
    with pytest.raises(TypeError):
        Memory(
                    content="This to negative access count",
                    memory_type=MemoryType.EPISODIC,
                    access_count=value
                )

@pytest.mark.parametrize("value",[True, False])
def test_boolean_access_count_rejection(value):
    with pytest.raises(TypeError):
        Memory(
            content="This is to test boolean values in access_count.",
            memory_type = MemoryType.SEMANTIC,
            access_count=value
        )

   
@pytest.mark.parametrize("value",[-1,-2,-0.1])
def test_negative_decay_rate(value):
    with pytest.raises(ValueError):
        Memory(
            content = "This to test -ve decay rates",
            memory_type=MemoryType.EPISODIC,
            decay_rate=value
        )

@pytest.mark.parametrize("value",[0.1,0.2,0.6,0.9])
def test_valid_decay_rate(value):
    memory=Memory(
        content="This is to test decay.",
        memory_type=MemoryType.WORKING,
        decay_rate=value
    )
    assert memory.decay_rate == value

@pytest.mark.parametrize("value",[True,False])
def test_boolean_decay_rate_rejection(value):
    with pytest.raises(TypeError):
        Memory(
            content="Testing boolean decay rate",
            memory_type=MemoryType.EPISODIC,
            decay_rate=value
        )
 


@pytest.mark.parametrize("value",[float("inf"), float("-inf"), float("nan")])
def test_extreme_decay_rate(value):
    with pytest.raises(ValueError):
        Memory(
            content="This is to test extreme values.",
            memory_type=MemoryType.SEMANTIC,
            decay_rate=value
        )
    

def test_last_access_at():
    naive_timestamp = datetime.now()

    with pytest.raises(ValueError):
        Memory(
            content="Testing last access",
            memory_type=MemoryType.SEMANTIC,
            last_accessed_at=naive_timestamp,
        )

     

def test_valid_timezone_aware_last_accessed_at():
    timestamp = datetime.now(UTC)

    memory = Memory(
        content="Testing valid timestamp.",
        memory_type=MemoryType.SEMANTIC,
        last_accessed_at=timestamp,
    )

    assert memory.last_accessed_at == timestamp


#access

def test_record_first_access():
    memory=Memory(
        content="User prefers Python",
        memory_type=MemoryType.SEMANTIC
    )

    memory.record_access()

    assert memory.access_count==1
    assert memory.last_accessed_at is not None

def test_record_multiple_accesses():
    memory=Memory(
        content = "User prefers Python",
        memory_type = MemoryType.SEMANTIC,
    )

    memory.record_access()
    memory.record_access()
    memory.record_access()

    assert memory.access_count == 3

def test_record_access_does_not_modify_memory():
    memory = Memory(
        content="This is to test access.",
        memory_type=MemoryType.EPISODIC
    )

    original_content = memory.content
    original_created_at = memory.created_at
    original_updated_at = memory.updated_at

    memory.record_access()

    assert memory.content == original_content
    assert memory.created_at == original_created_at
    assert memory.updated_at == original_updated_at

def test_record_access_preserves_importance_and_decay_rate():
    memory = Memory(
        content="User prefers Python",
        memory_type=MemoryType.SEMANTIC,
        importance=0.8,
        decay_rate=0.1
    )

    memory.record_access()

    assert memory.importance ==0.8
    assert memory.decay_rate ==0.1
