import json

import pytest

from memory_on_steroids.adaptive.state.json import JSONAdaptiveStateStore
from memory_on_steroids.models import AdaptiveModel


@pytest.fixture
def file_path(tmp_path):
    return tmp_path / "adaptive_state.json"

@pytest.fixture
def store(file_path):
    return JSONAdaptiveStateStore(file_path)

@pytest.fixture
def model():
    return AdaptiveModel()

def test_save_ad_load_model(store, model):
    store.save("agent-1", model)

    loaded_model = store.load("agent-1")

    assert loaded_model is not None
    assert loaded_model.weights == model.weights
    assert loaded_model.bias == model.bias
    assert loaded_model.sample_count == model.sample_count
    assert loaded_model.version == model.version
    assert loaded_model.updated_at == model.updated_at


def test_load_missing_file_returns_none(store):
    assert store.load('agent-1') is None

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

    updated_model = AdaptiveModel(sample_count = 20)
    store.save("agent-1", updated_model)

    assert store.load("agent-1").sample_count == 20

def test_reset_existing_agent(store,model):
    store.save("agent-1", model)

    assert store.reset("agent-1") is True
    assert store.load("agent-1") is None

def test_rest_unknown_agent_returns_false(store):
    assert store.reset("unknown-agent") is False

@pytest.mark.parametrize("agent_id",[None,123, [], {}])
def test_rejects_invalid_agent_id_type(store,agent_id):
    with pytest.raises(TypeError, match="agent_id must be a string"):
        store.load(agent_id)

@pytest.mark.parametrize("agent_id", ["", " ", "   "])
def test_rejects_empty_agent_id(store, agent_id):
    with pytest.raises(ValueError, match="agent_id cannot be empty"):
        store.load(agent_id)


def test_rejects_invalid_model_type(store):
    with pytest.raises(TypeError, match="model must be an AdaptiveModel"):
        store.save("agent-1", "invalid-model")


def test_rejects_malformed_json(store, file_path):
    file_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        store.load("agent-1")


def test_rejects_invalid_timestamp(store, file_path):
    data = {
        "version": 1,
        "agents": {
            "agent-1": {
                "weights": AdaptiveModel().weights,
                "bias": 0.0,
                "sample_count": 0,
                "version": 1,
                "updated_at": "invalid-timestamp",
            }
        },
    }

    file_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid updated_at timestamp"):
        store.load("agent-1")


def test_rejects_naive_timestamp(store, file_path):
    data = {
        "version": 1,
        "agents": {
            "agent-1": {
                "weights": AdaptiveModel().weights,
                "bias": 0.0,
                "sample_count": 0,
                "version": 1,
                "updated_at": "2026-12-20T10:00:00",
            }
        },
    }

    file_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="updated_at must be timezone-aware"):
        store.load("agent-1")


def test_creates_parent_directory(file_path):
    nested_path = file_path.parent / "nested" / "adaptive_state.json"
    nested_store = JSONAdaptiveStateStore(nested_path)

    nested_store.save("agent-1", AdaptiveModel())

    assert nested_path.exists()
    assert nested_store.load("agent-1") is not None


def test_save_does_not_share_model_reference(store, model):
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
