from datetime import UTC, datetime, timedelta

import pytest

from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.retrieval.base import MemoryRanker
from memory_on_steroids.retrieval.engine import RetrievalEngine
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


class ReverseRanker(MemoryRanker):
    def rank(self,query: str, memories:list[Memory])->list[Memory]:
        return list(reversed(memories))


def test_retrieve_all_memories():
    store = InMemoryStore()

    memory1 = Memory(
        content="Rahul is an Entrepreneur and Engineer",
        memory_type=MemoryType.EPISODIC
    )

    memory2 = Memory(
        content ="Rahul can be annoying sometime",
        memory_type=MemoryType.SEMANTIC
    )

    store.add(memory1)
    store.add(memory2)

    retrieve = RetrievalEngine(store=store)
    results = retrieve.retrieve()

    assert memory1 in results
    assert memory2 in results
    assert len(results)==2


def test_retrieve_memories_by_type():

    store = InMemoryStore()

    memory1 = Memory(
        content="This is episodic memory",
        memory_type=MemoryType.EPISODIC
    )

    memory2 = Memory(
        content="This is semantic memory",
        memory_type=MemoryType.SEMANTIC
    )

    memory3 = Memory(
        content="This is procedural memory",
        memory_type=MemoryType.PROCEDURAL
    )


    store.add(memory1)
    store.add(memory2)
    store.add(memory3)

    engine = RetrievalEngine(store=store)
    results = engine.retrieve(memory_type=MemoryType.SEMANTIC)

    assert  len(results)==1
    
    for memory in results:
        assert (memory.memory_type==MemoryType.SEMANTIC)

    assert results ==[memory2]

def test_retrieve_memories_by_source():

    store =InMemoryStore()

    memory1 = Memory(
        content ="The source for this content is conversation with user",
        source="conversation",
        memory_type=MemoryType.EPISODIC

    )
    memory2 = Memory(
            content ="The source for this content is conversation with user and is placed in 2nd memory",
            source="conversation",
            memory_type=MemoryType.EPISODIC
    
        )
    memory3 = Memory(
        content = "This source of the memory is user_profile",
        source ="user_profile",
        memory_type=MemoryType.EPISODIC
    )

    store.add(memory1)
    store.add(memory2)
    store.add(memory3)

    engine = RetrievalEngine(store=store)
    results = engine.retrieve(source="conversation")

    assert memory1 in results
    assert memory2 in results
    assert memory3 not in results
    assert len(results)==2

def test_retrieve_memories_by_metadata():
    store = InMemoryStore()
    memory1 = Memory(
        content="Tell me about Theory of relativity.",
        memory_type = MemoryType.EPISODIC,
        metadata ={"user_id":"101","category":"education"}
    )

    memory2 = Memory(
            content="How do I become a scientist",
            memory_type = MemoryType.EPISODIC,
            metadata ={"user_id":"101","category":"career"}
        )

    memory3 = Memory(
        content="What is the radius of earth",
        memory_type = MemoryType.EPISODIC,
        metadata={"user_id":"102","category":"education"}
    )

    store.add(memory1)
    store.add(memory2)
    store.add(memory3)

    engine = RetrievalEngine(store=store)
    results = engine.retrieve(metadata={"user_id":"101","category":"education"})

    assert memory1 in results
    assert memory2 not in results
    assert memory3 not in results
    assert len(results)==1

def test_retrieve_memories_by_created_after():

    now =  datetime.now(UTC)
    store = InMemoryStore()


    memory1 = Memory(
            content ="The source for this content is conversation with user",
            source="conversation",
            memory_type=MemoryType.EPISODIC,
            created_at = now-timedelta(days=5)
    
        )
    memory2 = Memory(
                content ="The source for this content is conversation with user and is placed in 2nd memory",
                source="conversation",
                memory_type=MemoryType.SEMANTIC,
                created_at = now-timedelta(days=2)
        
            )
    memory3 = Memory(
            content = "This source of the memory is user_profile",
            source ="user_profile",
            memory_type=MemoryType.WORKING,
            created_at = now
        )

    store.add(memory1)
    store.add(memory2)
    store.add(memory3)
    
    engine = RetrievalEngine(store)
    results = engine.retrieve(
        created_after=now-timedelta(days=4)
    )

    assert memory1 not in results
    assert memory2 in results
    assert memory3 in results

    assert len(results)==2

def test_retrieve_memories_by_created_before():

    store = InMemoryStore()
    now =  datetime.now(UTC)


    memory1 = Memory(
            content ="The source for this content is conversation with user",
            source="conversation",
            memory_type=MemoryType.EPISODIC,
            created_at = now-timedelta(days=5)
    
        )
    memory2 = Memory(
                content ="The source for this content is conversation with user and is placed in 2nd memory",
                source="conversation",
                memory_type=MemoryType.SEMANTIC,
                created_at = now-timedelta(days=2)
        
            )
    memory3 = Memory(
            content = "This source of the memory is user_profile",
            source ="user_profile",
            memory_type=MemoryType.WORKING,
            created_at = now
        )

    store.add(memory1)
    store.add(memory2)
    store.add(memory3)
    
    engine = RetrievalEngine(store)
    results = engine.retrieve(
        created_before=now-timedelta(days=2)
    )

    assert memory1 in results
    assert memory2 in results
    assert memory3 not in results

    assert len(results)==2


def test_retrieval_uses_ranker():
    store = InMemoryStore()
    memory1 = Memory(
                content ="The source for this content is conversation with user",
                source="conversation",
                memory_type=MemoryType.EPISODIC,
                
        
            )
    memory2 = Memory(
                    content ="The source for this content is conversation with user and is placed in 2nd memory",
                    source="conversation",
                    memory_type=MemoryType.EPISODIC,
                    
            
                )
    memory3 = Memory(
                content = "This source of the memory is user_profile",
                source ="user_profile",
                memory_type=MemoryType.EPISODIC,
               
            )

    store.add(memory1)
    store.add(memory2)
    store.add(memory3)

    engine = RetrievalEngine(
        store=store,
        ranker=ReverseRanker()
    )
    results = engine.retrieve()

    assert results == [memory3, memory2, memory1]


def test_retrieve_memories_with_offset():
    store = InMemoryStore()
    memory1 = Memory(
                    content ="The source for this content is conversation with user",
                    source="conversation",
                    memory_type=MemoryType.EPISODIC,
                    
            
                )
    memory2 = Memory(
                        content ="The source for this content is conversation with user and is placed in 2nd memory",
                        source="conversation",
                        memory_type=MemoryType.EPISODIC,
                        
                
                    )
    memory3 = Memory(
                    content = "This source of the memory is user_profile",
                    source ="user_profile",
                    memory_type=MemoryType.EPISODIC,
                   
                )

    memory4 = Memory(
                    content ="This is memory 4",
                    memory_type=MemoryType.EPISODIC,
                    
            
                )
    memory5 = Memory(
                        content ="This is memory 5",
                        source="conversation",
                        memory_type=MemoryType.EPISODIC,
                        
                
                    )

    store.add(memory1)
    store.add(memory2)
    store.add(memory3)
    store.add(memory4)
    store.add(memory5)

    engine = RetrievalEngine(
        store=store,
    )

    results = engine.retrieve(offset=2)

    assert results == [memory3, memory4, memory5]
    assert len(results)==3


def test_retrieve_memories_with_limit():
    store=InMemoryStore()
    memory1 = Memory(
                        content ="The source for this content is conversation with user",
                        source="conversation",
                        memory_type=MemoryType.EPISODIC,
                        
                
                    )
    memory2 = Memory(
                            content ="The source for this content is conversation with user and is placed in 2nd memory",
                            source="conversation",
                            memory_type=MemoryType.EPISODIC,
                            
                    
                        )
    memory3 = Memory(
                        content = "This source of the memory is user_profile",
                        source ="user_profile",
                        memory_type=MemoryType.EPISODIC,
                       
                    )
    
    memory4 = Memory(
                        content ="This is memory 4",
                        memory_type=MemoryType.EPISODIC,
                        
                
                    )
    memory5 = Memory(
                            content ="This is memory 5",
                            source="conversation",
                            memory_type=MemoryType.EPISODIC,
                            
                    
                        )

    store.add(memory1)
    store.add(memory2)
    store.add(memory3)
    store.add(memory4)
    store.add(memory5)

    engine = RetrievalEngine(
        store=store
    )

    results = engine.retrieve(limit=3)

    assert results==[memory1,memory2,memory3]
    assert len(results)==3

def test_ranking_happens_before_pagination():
    
    store=InMemoryStore()
    memory1 = Memory(
                        content ="The source for this content is conversation with user",
                        source="conversation",
                        memory_type=MemoryType.EPISODIC,
                        
                
                    )
    memory2 = Memory(
                            content ="The source for this content is conversation with user and is placed in 2nd memory",
                            source="conversation",
                            memory_type=MemoryType.EPISODIC,
                            
                    
                        )
    memory3 = Memory(
                        content = "This source of the memory is user_profile",
                        source ="user_profile",
                        memory_type=MemoryType.EPISODIC,
                       
                    )
    
    memory4 = Memory(
                        content ="This is memory 4",
                        memory_type=MemoryType.EPISODIC,
                        
                
                    )
    memory5 = Memory(
                            content ="This is memory 5",
                            source="conversation",
                            memory_type=MemoryType.EPISODIC,
                            
                    
                        )

    store.add(memory1)
    store.add(memory2)
    store.add(memory3)
    store.add(memory4)
    store.add(memory5)

    engine = RetrievalEngine(
        store=store,
        ranker=ReverseRanker()
    )

    results = engine.retrieve(offset=1, limit=2)

    assert results==[memory4,memory3]
    assert len(results)==2

def test_memory_query_rejects_negative_limit():
    with pytest.raises(ValueError):
        MemoryQuery(limit=-1)

def test_memory_query_rejects_negative_offset():
    with pytest.raises(ValueError):
        MemoryQuery(offset=-1)

def test_memory_query_rejects_invalid_date_range():
    now = datetime.now(UTC)

    with pytest.raises(ValueError):
        MemoryQuery(
            created_after=now,
            created_before = now - timedelta(days=1)
        )

def test_atomicity():

    memory = Memory(
        content="This is to test atomicity",
        memory_type=MemoryType.EPISODIC,
        source="wikipedia",
        metadata={"id": 101, "usecase":"testing atomicity"}
    )


    with pytest.raises(TypeError):
        memory.update(
                content="Atomicity Tested",
                metadata={
                    "id":101,
                     "usecase":"atomicity tested"
                },
                source=123
            )

    assert memory.content=="This is to test atomicity"
    assert memory.source=="wikipedia"
    assert memory.metadata=={"id": 101, "usecase":"testing atomicity"}


    
 

     

     








    
 

     

     





