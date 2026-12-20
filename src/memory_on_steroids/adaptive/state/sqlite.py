import json
import sqlite3
from datetime import datetime
from pathlib import Path

from memory_on_steroids.adaptive.state.base import AdaptiveStateStore
from memory_on_steroids.models import AdaptiveModel


class SQLiteAdaptiveStateStore(AdaptiveStateStore):
    """SQLite-based persistence for adaptive model state."""

    def __init__(self, database_path:str | Path) -> None:
        if not isinstance(database_path, (str, Path)):
            raise TypeError("database_path must be a string or Path")

        if not str(database_path).strip():
            raise ValueError("database_path cannot be empty")

        if str(database_path) == ":memory:":
            raise ValueError("Use InMemoryAdaptiveStateStore for in-memory storage")
        
        self.database_path = Path(database_path)

        if str(database_path) != ":memory:":
            self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self._initialize_database()

    def _validate_agent_id(self, agent_id:str)-> None:
        if not isinstance(agent_id, str):
            raise TypeError("agent_id must be a string")

        if not agent_id.strip():
            raise ValueError("agent_id cannot be empty")

    def _serialize_model(self, model:AdaptiveModel)->tuple:
        if not isinstance(model,AdaptiveModel):
            raise TypeError("model must be an AdaptiveModel")

        return (
            json.dumps(model.weights, allow_nan=False),
            model.bias,
            model.sample_count,
            model.version,
            model.updated_at.isoformat(),
        )

    def _deserialize_model(self, row: tuple) -> AdaptiveModel:
        try:
            weights = json.loads(row[0])
            updated_at = datetime.fromisoformat(row[4])

        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError("invalid adaptive model data in database") from exc

        return AdaptiveModel(
            weights=weights,
            bias = row[1],
            sample_count=row[2],
            version=row[3],
            updated_at = updated_at
        )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        return connection

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS adaptive_models (
                agent_id TEXT PRIMARY KEY,
                weights TEXT NOT NULL,
                bias REAL NOT NULL,
                sample_count INTEGER NOT NULL,
                version INTEGER NOT NULL,
                updated_at TEXT NOT NULL
                )"""
            )

    def load(self, agent_id: str)-> AdaptiveModel | None:
        self._validate_agent_id(agent_id)

        with self._connect() as connection:
            row = connection.execute(
                """
SELECT weights, bias, sample_count, version, updated_at
FROM adaptive_models
WHERE agent_id = ?
""",
(agent_id,),).fetchone()

        if row is None:
            return None

        return self._deserialize_model(row)

    def save(self, agent_id: str, model: AdaptiveModel) -> None:
        self._validate_agent_id(agent_id)
        serialize_model = self._serialize_model(model)

        with self._connect() as connection:
            connection.execute(
                """INSERT INTO adaptive_models(
                agent_id,
                weights,
                bias,
                sample_count,
                version,
                updated_at)
                VALUES(?,?,?,?,?,?) ON CONFLICT(agent_id)
                DO UPDATE SET
                   weights = excluded.weights,
                   bias= excluded.bias,
                   sample_count = excluded.sample_count,
                   version=excluded.version,
                   updated_at = excluded.updated_at""",
                   (agent_id, *serialize_model),
            )

    def reset(self, agent_id: str) -> bool:
        self._validate_agent_id(agent_id)

        with self._connect() as connection:
            cursor = connection.execute(
                """DELETE FROM adaptive_models
                WHERE agent_id = ?""",
                (agent_id,),
            )

            return cursor.rowcount > 0

