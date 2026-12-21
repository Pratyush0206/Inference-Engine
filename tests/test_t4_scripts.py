"""The T4 scripts' main functions, with a tiny CPU model in place of the GPU."""

import json

import pytest
import torch
import transformers
from conftest import VOCAB
from test_forward import ReplayByRerunning, SegmentsByRerunning

import run_practice
import submission
from experiments import fast_forward, suite
from practice.workloads import random_ids


class TinyTokenizer:
    vocab_size = VOCAB

    def encode(self, text, add_special_tokens):
        return [ord(c) % VOCAB for c in text[:20_000]]


@pytest.fixture
def fake_t4(context, monkeypatch):
    for module in (submission, fast_forward):
        monkeypatch.setattr(module, "GraphForward", ReplayByRerunning)
        monkeypatch.setattr(module, "SegmentedForward", SegmentsByRerunning)
    monkeypatch.setattr(ReplayByRerunning, "_free_mib", staticmethod(lambda: 1e6))
    for module in (run_practice, suite):
        monkeypatch.setattr(module, "require_t4", lambda: "fake T4")
        monkeypatch.setattr(module, "load_context", lambda: context)
    for name, value in {
        "synchronize": None,
        "memory_reserved": 0,
        "reset_peak_memory_stats": None,
        "max_memory_allocated": 0,
        "mem_get_info": (1, 2),
    }.items():
        monkeypatch.setattr(torch.cuda, name, lambda value=value: value)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: TinyTokenizer()
    )
    submission._forwards.clear()
    yield
    submission._forwards.clear()


def test_fast_forward_main(fake_t4, monkeypatch, tmp_path):
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["fast_forward", "--prompts", "2", "--out", str(out)])
    fast_forward.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["recording"]["segmented"]["graphs"] == 2 * 3  # two layers plus the end
    assert result["recording"]["full"]["graphs"] == 837
    assert set(result["comparison"]) == {"lean", "segmented", "full"}


def test_suite_main(fake_t4, monkeypatch, tmp_path):
    out = tmp_path / "out.json"
    monkeypatch.setattr(suite, "prose", lambda tokenizer: random_ids(VOCAB))
    argv = ["suite", "--traces", "1", "--trials", "1", "--designs", "segmented", "full"]
    monkeypatch.setattr("sys.argv", [*argv, "--out", str(out)])
    suite.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result["estimate"]) == {"segmented", "full"}
    assert all(e["correctness"] == 30 for e in result["estimate"].values())
