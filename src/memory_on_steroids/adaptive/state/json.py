import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from memory_on_steroids.adaptive.state.base import AdaptiveStateStore
from memory_on_steroids.models import AdaptiveModel


class JSONAdaptiveStateStore(AdaptiveStateStore):
    """JSON-based persistence for adaptive model state."""

    STORAGE_VERSION = 1

    def __init__(self, file_path: str | Path)->None:
        if not isinstance(file_path, (str, Path)):
            raise TypeError("file_path must be a string or Path")

        if not str(file_path).strip():
            raise ValueError("file_path cannot be empty")
        
        self.file_path = Path(file_path)

    def _validate_agent_id(self,agent_id: str) -> None:
        if not isinstance(agent_id, str):
            raise TypeError("agent_id must be a string")

        if not agent_id.strip():
            raise ValueError("agent_id cannot be empty")

    def _serialize_model(self, model: AdaptiveModel) -> dict:
        if not isinstance(model, AdaptiveModel):
            raise TypeError("model must be an AdaptiveModel")

        return {
            "weights": model.weights.copy(),
            "bias": model.bias,
            "sample_count": model.sample_count,
            "version": model.version,
            "updated_at": model.updated_at.isoformat()
        }

    def _deserialize_model(self, data: dict) -> AdaptiveModel:
        if not isinstance(data, dict):
            raise TypeError("model data must be a dictionary")

        required_fields = {
            "weights",
            "bias",
            "sample_count",
            "version",
            "updated_at"
        }

        if set(data) != required_fields:
            raise ValueError("invalid adaptive model data structure")

        try:
            updated_at = datetime.fromisoformat(data["updated_at"])
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid updated_at timestamp") from exc

        return AdaptiveModel(
            weights=data["weights"],
            bias=data["bias"],
            sample_count=data["sample_count"],
            version=data["version"],
            updated_at=updated_at
        )

    def _read_data(self) -> dict:
        if not self.file_path.exists():
            return{
                "version": self.STORAGE_VERSION,
                "agents":{}
            }

        try:
            with self.file_path.open("r",encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError("adaptive state file contains invalid JSON") from exc

        if not isinstance(data, dict):
            raise TypeError("Adaptive state file must contain a JSON object")

        if (
            isinstance(data.get("version"),bool) or data.get("version") != self.STORAGE_VERSION
        ):
            raise ValueError("unsupported adaptive state storage version")

        if not isinstance(data.get("agents"),dict):
            raise TypeError("adaptive state file must contain an agents dictionary")

        return data

    def _write_data(self,data:dict) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.file_path.parent,
                delete=False,
                suffix=".tmp"
            ) as file:
                temp_path = Path(file.name)

                json.dump(data, file, indent=4, allow_nan=False)
                file.write("\n")

                file.flush()
                os.fsync(file.fileno())

            temp_path.replace(self.file_path)

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()


    def load(self, agent_id: str) -> AdaptiveModel | None:
        self._validate_agent_id(agent_id)

        data = self._read_data()
        model_data = data["agents"].get(agent_id)

        if model_data is None:
            return None

        return self._deserialize_model(model_data)

    def save(self, agent_id: str, model: AdaptiveModel) -> None:
        self._validate_agent_id(agent_id)

        if not isinstance(model, AdaptiveModel):
            raise TypeError("model must be an AdaptiveModel")

        data = self._read_data()

        data["agents"][agent_id] = self._serialize_model(model)

        self._write_data(data)

    def reset(self, agent_id: str) -> bool:
        self._validate_agent_id(agent_id)

        data = self._read_data()

        if agent_id not in data["agents"]:
            return False

        del data["agents"][agent_id]

        self._write_data(data)

        return True