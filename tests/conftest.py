"""Shared test helpers: a tiny random Qwen2 on CPU and a controllable clock."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VOCAB = 97


class FakeClock:
    """Time moves only when a test engine advances it or the driver waits."""

    def __init__(self):
        self.ms = 0.0

    def now(self) -> float:
        return self.ms

    def wait_until(self, target_ms: float) -> None:
        self.ms = max(self.ms, target_ms)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture(scope="session")
def context():
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    return SimpleNamespace(
        target=Qwen2ForCausalLM(config).eval(), device="cpu", eos_id=0, max_active=8
    )
