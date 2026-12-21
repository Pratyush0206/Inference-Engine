"""The T4 scripts' main functions, with a tiny CPU model in place of the GPU."""

import json
from pathlib import Path

import pytest
import torch
import transformers
from conftest import VOCAB
from test_forward import ReplayByRerunning, SegmentsByRerunning

import run_practice
import submission
from experiments import fast_forward, fresh, suite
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
    for module in (run_practice, suite, fresh):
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


def test_fresh_main(fake_t4, context, monkeypatch, tmp_path):
    request = dict(request_id="canary", arrival_ms=0, prompt_ids=[5] * 16, output_tokens=4)
    tokens = fresh.oracle_outputs(context.target, "cpu", [request])["canary"]
    canary = {
        "revision": fresh.TARGET_REVISION,
        "request": request,
        "expected_token_ids": tokens,
    }
    burst = [dict(request_id="a", arrival_ms=0, prompt_ids=[3] * 300, output_tokens=5)]
    (tmp_path / "public-oracle.json").write_text(json.dumps(canary), encoding="utf-8")
    (tmp_path / "public-inputs.json").write_text(json.dumps({"burst": burst}), encoding="utf-8")
    monkeypatch.setattr(fresh, "ROOT", tmp_path)
    monkeypatch.setattr(
        fresh, "WARMUP", [dict(r, prompt_ids=[t % VOCAB for t in r["prompt_ids"]]) for r in fresh.WARMUP]
    )
    monkeypatch.setattr("sys.argv", ["fresh", "burst"])
    fresh.main()
    result = json.loads((tmp_path / "results/fresh_burst.json").read_text(encoding="utf-8"))
    assert result["canary"]["passed"] and result["within_limits"]
    assert [t["exact_fraction"] for t in result["trials"]] == [1, 1, 1]
    wrong = dict(canary, expected_token_ids=[tokens[0] + 1, *tokens[1:]])
    assert not fresh.check_canary(context, wrong)["passed"]


def test_the_official_canary_is_for_our_model_and_libraries():
    root = Path(__file__).resolve().parents[1]
    canary = json.loads((root / "public-oracle.json").read_text(encoding="utf-8"))
    assert canary["revision"] == fresh.TARGET_REVISION
    assert (canary["dtype"], canary["torch"]) == ("float16", "2.12.0+cu126")
    assert len(canary["expected_token_ids"]) == canary["request"]["output_tokens"] == 4
