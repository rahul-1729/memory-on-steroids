import sqlite3

import pytest

from memory_on_steroids.adaptive.state.sqlite import (
    SQLiteAdaptiveStateStore,
)
from memory_on_steroids.models import AdaptiveModel


@pytest.fixture
def store(tmp_path):
    database_path = tmp_path / "adaptive_state.db"
    return SQLiteAdaptiveStateStore(database_path)


@pytest.fixture
def model():
    return AdaptiveModel()


def test_save_and_load_model(store, model):
    store.save("agent-1", model)

    loaded_model = store.load("agent-1")

    assert loaded_model is not None
    assert loaded_model.weights == model.weights
    assert loaded_model.bias == model.bias
    assert loaded_model.sample_count == model.sample_count
    assert loaded_model.version == model.version
    assert loaded_model.updated_at == model.updated_at


def test_load_unknown_agent_returns_none(store):
    assert store.load("unknown-agent") is None


def test_save_multiple_agents_independently(store):
    model_a = AdaptiveModel()
    model_b = AdaptiveModel()

    model_a.weights["importance"] = 0.8
    model_b.weights["importance"] = 0.3

    store.save("agent-1", model_a)
    store.save("agent-2", model_b)

    assert store.load("agent-1").weights["importance"] == 0.8
    assert store.load("agent-2").weights["importance"] == 0.3


def test_save_replaces_existing_model(store):
    store.save("agent-1", AdaptiveModel())

    updated_model = AdaptiveModel(sample_count=20)
    store.save("agent-1", updated_model)

    assert store.load("agent-1").sample_count == 20


def test_reset_existing_agent(store, model):
    store.save("agent-1", model)

    assert store.reset("agent-1") is True
    assert store.load("agent-1") is None


def test_reset_unknown_agent_returns_false(store):
    assert store.reset("unknown-agent") is False


@pytest.mark.parametrize("agent_id", [None, 123, [], {}])
def test_rejects_invalid_agent_id_type(store, agent_id):
    with pytest.raises(TypeError, match="agent_id must be a string"):
        store.load(agent_id)


@pytest.mark.parametrize("agent_id", ["", " ", "  "])
def test_rejects_empty_agent_id(store, agent_id):
    with pytest.raises(ValueError, match="agent_id cannot be empty"):
        store.load(agent_id)


def test_save_uses_independent_model_data(store, model):
    store.save("agent-1", model)

    model.weights["importance"] = 0.1

    loaded_model = store.load("agent-1")

    assert loaded_model.weights["importance"] == 0.6


def test_load_returns_independent_model(store, model):
    store.save("agent-1", model)

    loaded_model = store.load("agent-1")
    loaded_model.weights["importance"] = 0.1

    stored_model = store.load("agent-1")

    assert stored_model.weights["importance"] == 0.6


def test_rejects_invalid_model_type(store):
    with pytest.raises(TypeError, match="model must be an AdaptiveModel"):
        store.save("agent-1", "invalid-model")


def test_persistence_across_store_instances(tmp_path, model):
    database_path = tmp_path / "adaptive_state.db"

    first_store = SQLiteAdaptiveStateStore(database_path)
    first_store.save("agent-1", model)

    second_store = SQLiteAdaptiveStateStore(database_path)

    loaded_model = second_store.load("agent-1")

    assert loaded_model is not None
    assert loaded_model.weights == model.weights
    assert loaded_model.bias == model.bias
    assert loaded_model.sample_count == model.sample_count


def test_creates_parent_directory(tmp_path):
    database_path = tmp_path / "nested" / "adaptive_state.db"

    nested_store = SQLiteAdaptiveStateStore(database_path)
    nested_store.save("agent-1", AdaptiveModel())

    assert database_path.exists()
    assert nested_store.load("agent-1") is not None


def test_agent_id_is_primary_key(store):
    with sqlite3.connect(store.database_path) as connection:
        columns = connection.execute(
            "PRAGMA table_info(adaptive_models)"
        ).fetchall()

    agent_id_column = next(
        column for column in columns if column[1] == "agent_id"
    )

    assert agent_id_column[5] == 1
