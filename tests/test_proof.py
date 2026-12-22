"""The design-choice experiment, with a tiny CPU model in place of the T4."""

import json

from conftest import VOCAB
from test_t4_scripts import fake_t4  # noqa: F401 (fixture)

from experiments import proof
from practice.workloads import random_ids


def test_proof_main(fake_t4, context, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(proof, "require_t4", lambda: "fake T4")
    monkeypatch.setattr(proof, "load_context", lambda: context)
    monkeypatch.setattr(proof, "CONTENT", random_ids(VOCAB))
    monkeypatch.setattr(proof, "ROOT", tmp_path)
    fixture = [
        dict(request_id=f"r{i}", arrival_ms=0, prompt_ids=[i + 1] * 200, output_tokens=6, steady=i < 4)
        for i in range(10)
    ]
    burst = [dict(r, steady=False) for r in fixture]
    inputs = {"burst": burst, "pressure": fixture}
    (tmp_path / "public-inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["proof", "--trials", "1"])
    proof.main()
    result = json.loads((tmp_path / "results/proof.json").read_text(encoding="utf-8"))
    assert list(result["workloads"]["burst"]) == ["submitted", "no queue rule", "no prefix reuse"]
    assert len(result["workloads"]) == 4
    for case in result["workloads"].values():
        assert all(v["median"]["exact_fraction"] == 1 for v in case.values())
    assert set(result["decode_after_512_tokens"]) == {"without graphs", "submitted"}


def test_the_strict_rule_breaks_the_guard_in_simulation(monkeypatch):
    """The two workloads sent to the T4 really are ones where the early rule fails."""
    for seed in proof.STRICT_RULE_SEEDS:
        fixture = proof.pressure(seed, proof.CONTENT)
        monkeypatch.setattr(proof, "pressure", lambda seed, content, fixture=fixture: fixture)
        result = proof.simulate_strict_rule(1)
        monkeypatch.undo()
        assert result["strict queue rule"]["broken"] == 1
        assert result["submitted"]["broken"] == 0
