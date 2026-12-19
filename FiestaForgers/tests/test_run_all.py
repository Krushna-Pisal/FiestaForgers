"""Integration: the experiment runner produces every results file the UI needs."""
import json
EXPECTED = ["e1_baselines", "e2_privacy_utility", "e3_membership_inference", "e4_attack_matrix",
            "e5_convergence", "e6_communication", "e7_analytics", "e8_ledger", "e9_governance",
            "passport", "manifest"]


def test_run_all_quick(quick_results):
    tmp_path, p = quick_results
    assert "failed to converge" not in p.stderr          # absl noise is filtered
    for name in EXPECTED:
        with open(tmp_path / f"{name}.json") as f:
            json.load(f)
    e9 = json.load(open(tmp_path / "e9_governance.json"))
    assert e9["verification"]["genuine"]["signature_valid"]
    assert not e9["verification"]["tampered_metrics"]["signature_valid"]
    e8 = json.load(open(tmp_path / "e8_ledger.json"))
    pc = e8["persistence_check"]
    assert pc["eps_before"] == pc["eps_after_reload"]
    assert any(e["event"] == "budget_exhausted" for e in e8["events"])
    assert (tmp_path / "model_current.npy").exists() and (tmp_path / "ledger.json").exists()
