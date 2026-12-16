import pytest

from memory_on_steroids.models import Memory
from memory_on_steroids.retrieval.fusion import RankFusion
from memory_on_steroids.types import MemoryType


def test_rank_fusion_combines_two_rankings():
    memory_a=Memory(
        content="Memory A",
        memory_type=MemoryType.EPISODIC
    )

    memory_b = Memory(
        content="Memory B",
        memory_type=MemoryType.EPISODIC
    )

    memory_c = Memory(
        content="Memory C",
        memory_type=MemoryType.EPISODIC
    )

    relevance_ranking =[memory_a,memory_b,memory_c]
    lifecycle_ranking=[memory_b,memory_c,memory_a]

    fusion = RankFusion()

    results = fusion.combine(
        relevance_ranking,
        lifecycle_ranking
    )

    assert len(results)==3
    assert {memory.id for memory in results}=={
        memory_a.id,
        memory_b.id,
        memory_c.id
    }
    assert results[0]==memory_b

def test_rank_fusion_returns_empty_list_for_empty_rankings():
    fusion = RankFusion()
    results = fusion.combine([],[])

    assert results == []

def test_rank_fusion_handles_memory_missing_from_one_ranking():

    memory_a = Memory(
        content ="Memory A",
        memory_type=MemoryType.EPISODIC
    )
    memory_b = Memory(
        content = "Memory B",
        memory_type = MemoryType.EPISODIC
    )

    fusion = RankFusion()

    results = fusion.combine(
        relevance_ranking=[memory_a,memory_b], 
        lifecycle_ranking=[memory_b]
    )

    assert len(results)==2
    assert results[0]==memory_b

def test_rank_fusion_rejects_duplicate_memories():
    memory_a = Memory(
        content = "Memory A",
        memory_type = MemoryType.EPISODIC
    )

    fusion = RankFusion()

    with pytest.raises(ValueError, match="Duplicate"):
        fusion.combine(
            relevance_ranking = [memory_a,memory_a],
            lifecycle_ranking =[]
        )