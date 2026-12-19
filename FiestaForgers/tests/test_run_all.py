"""Integration: the experiment runner produces every results file the UI needs."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED = ["e1_baselines", "e2_privacy_utility", "e3_membership_inference", "e4_attack_matrix",
            "e4b_trust_holdout", "e5_convergence", "e6_communication", "e7_analytics", "e8_ledger",
            "e9_governance", "e10_calibration", "e11_client_selection", "passport", "manifest"]


def test_run_all_quick(quick_results):
    tmp_path, p = quick_results
    assert "failed to converge" not in p.stderr          # absl noise is filtered
    for name in EXPECTED:
        with open(tmp_path / f"{name}.json") as f:
            json.load(f)
    e9 = json.loads((tmp_path / "e9_governance.json").read_text())
    assert e9["verification"]["genuine"]["signature_valid"]
    assert not e9["verification"]["tampered_metrics"]["signature_valid"]
    e8 = json.loads((tmp_path / "e8_ledger.json").read_text())
    pc = e8["persistence_check"]
    assert pc["eps_before"] == pc["eps_after_reload"]
    assert any(e["event"] == "budget_exhausted" for e in e8["events"])
    assert (tmp_path / "model_current.npy").exists() and (tmp_path / "ledger.json").exists()


def test_readme_builds_from_results(quick_results, tmp_path, monkeypatch):
    import importlib.util
    d, _ = quick_results
    monkeypatch.setenv("MEDFED_RESULTS_DIR", str(d))
    spec = importlib.util.spec_from_file_location("build_readme", os.path.join(ROOT, "docs", "build_readme.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", str(tmp_path))
    mod.main()
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    for section in ("E1", "E2", "E4", "E8", "E11", "Honest limitations", "mermaid"):
        assert section in text
    assert "{e1}" not in text and "not found" not in text.split("Deployment checks")[0]
