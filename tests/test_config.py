from dataclasses import FrozenInstanceError

import pytest

from memory_on_steroids.config import MemoryConfig
from memory_on_steroids.types import DecayStrategy


def test_memory_config_uses_hybrid_by_default():
    config = MemoryConfig()

    assert config.decay_strategy ==  DecayStrategy.HYBRID

@pytest.mark.parametrize("strategy",[DecayStrategy.EXPONENTIAL,DecayStrategy.HYBRID,DecayStrategy.ADAPTIVE])
def test_memory_config_accepts_exponential_strategy(strategy):
    config = MemoryConfig(decay_strategy=strategy)

    assert config.decay_strategy == strategy

def test_memory_config_accepts_hybrid_strategy():
    config = MemoryConfig(decay_strategy=DecayStrategy.HYBRID)

    assert config.decay_strategy == DecayStrategy.HYBRID

def test_memory_config_accepts_adaptive_strategy():
    config = MemoryConfig(decay_strategy=DecayStrategy.ADAPTIVE)

    assert config.decay_strategy == DecayStrategy.ADAPTIVE

def test_memory_config_rejects_invalid_decay_strategy():

    with pytest.raises(TypeError):
        MemoryConfig(decay_strategy = "invalid")

def test_memory_config_uses_default_decay_rate():
    config = MemoryConfig()

    assert config.default_decay_rate ==0.1

def test_memory_config_rejects_negative_decay_rate():
    with pytest.raises(ValueError):
        MemoryConfig(default_decay_rate=-0.1)

@pytest.mark.parametrize("rate",[float("-inf"),float("inf"),float("nan")])
def test_memory_config_rejects_invalid_decay_rate(rate):
    with pytest.raises(ValueError):
        MemoryConfig(default_decay_rate=rate)

def test_memory_config_can_disable_decay():
    config = MemoryConfig(enable_decay=False)

    assert config.enable_decay is False

def test_memory_config_is_immutable():
    config = MemoryConfig()

    with pytest.raises(FrozenInstanceError):
        config.enable_decay = False

@pytest.mark.parametrize("rate",[True,False,"0.1",None])
def test_memory_config_rejects_non_numeric_decay_rate(rate):
    with pytest.raises(TypeError):
        MemoryConfig(default_decay_rate=rate)
    

