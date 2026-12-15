from memory_on_steroids.models import Memory

class RankFusion():
    """Combine multiple ranked memory lists using Reciprocal Rank Fusion."""

    def __init__(
            self,
            relevance_weight:float=1.0,
            lifecycle_weight:float=1.0,
            k: int =60
    )-> None:
        self.relevance_weight=relevance_weight
        self.lifecycle_weight = lifecycle_weight
        self.k=k

    def combine(
            self,
            relevance_ranking: list[Memory],
            lifecycle_ranking: list[Memory]
       ) -> list[Memory]:

        """Combine relevance and lifecycle ranking using RRF."""


        scores: dict[str,float]={}
        memories: dict[str,Memory]={}

        rankings=[
            (relevance_ranking, self.relevance_weight),
            (lifecycle_ranking, self.lifecycle_weight)
        ]

        for ranking, weight in rankings:
            memory_ids =[memory.id for memory in ranking]
            if len(memory_ids)!=len(set(memory_ids)):
                raise ValueError("Duplicate memories found in ranking")
            for rank, memory in enumerate(ranking, start=1):
                memory_id = memory.id
                memories[memory_id]=memory

                scores[memory_id] = scores.get(memory_id,0.0) + (weight/(self.k + rank))

        ranked_ids = sorted(
            scores,
            key=lambda memory_id: scores[memory_id],
            reverse=True
        )

        return [memories[memory_id] for memory_id in ranked_ids ]