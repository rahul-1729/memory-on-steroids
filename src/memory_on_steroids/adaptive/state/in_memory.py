from copy import deepcopy

from memory_on_steroids.adaptive.state.base import AdaptiveStateStore
from memory_on_steroids.models import AdaptiveModel


class InMemoryAdaptiveStateStore(AdaptiveStateStore):
    """In-memory implementation of adaptive model state storage."""

    def __init__(self) -> None:
        self._models: dict[str,AdaptiveModel]={}

    def _validate_agent_id(self,agent_id: str) -> None:
        if not isinstance(agent_id,str):
            raise TypeError("agent_id must be a string")

        if not agent_id.strip():
            raise ValueError("agent_id cannot be empty")

    def load(self, agent_id: str) -> AdaptiveModel | None:
        self._validate_agent_id(agent_id)

        model = self._models.get(agent_id)

        return deepcopy(model) if model is not None else None

    def save(self, agent_id: str, model: AdaptiveModel) -> None:
        self._validate_agent_id(agent_id)

        if not isinstance(model, AdaptiveModel):
            raise TypeError("model must be an AdaptiveModel")

        self._models[agent_id] = deepcopy(model)

    def reset (self, agent_id: str) -> bool:
        self._validate_agent_id(agent_id)

        removed_model = self._models.pop(agent_id,None)

        return removed_model is not None
