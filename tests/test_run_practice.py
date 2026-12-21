"""The experiment command end to end, with a tiny CPU model in place of the T4."""

import json

import torch
from conftest import VOCAB

import run_practice


def test_results_file_has_the_required_schema(context, monkeypatch, tmp_path):
    data = json.loads((run_practice.ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    for rows in data.values():
        for row in rows:
            row["prompt_ids"] = [t % VOCAB for t in row["prompt_ids"]]
    inputs, out = tmp_path / "inputs.json", tmp_path / "results" / "practice.json"
    inputs.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setattr(run_practice, "require_t4", lambda: "fake T4")
    monkeypatch.setattr(run_practice, "load_context", lambda: context)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**20)
    argv = ["run_practice.py", "--inputs", str(inputs), "--out", str(out), "--variants", "baseline"]
    monkeypatch.setattr("sys.argv", argv)
    run_practice.main()

    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result["environment"]) == {"gpu", "torch", "transformers", "target_revision"}
    for workload, rows in data.items():
        trials = result["workloads"][workload]["baseline"]["trials"]
        assert len(trials) == 3
        for trial in trials:
            assert trial["peak_allocated_mib"] == 1
            for row in rows:
                name = row["request_id"]
                assert len(trial["token_ids"][name]) == row["output_tokens"]
                assert len(trial["commit_ms"][name]) == row["output_tokens"]
                assert trial["scheduled_arrival_ms"][name] <= trial["commit_ms"][name][0]
