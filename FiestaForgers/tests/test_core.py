"""Core correctness tests for the MedFederate library (pytest)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medfed.attacks import AttackSpec, membership_inference  # noqa: E402
from medfed.data import make_network  # noqa: E402
from medfed.fl import ClientConfig, aggregate, clip_per_example, local_train, run_federation  # noqa: E402
from medfed.governance import ModelRegistry, build_passport, verify_passport  # noqa: E402
from medfed.model import MLP  # noqa: E402
from medfed.privacy import DPConfig, PrivacyLedger, recommend, secure_aggregate  # noqa: E402
from medfed.trust import TrustEngine  # noqa: E402


@pytest.fixture(scope="module")
def net():
    return make_network(4, seed=0)


@pytest.fixture(scope="module")
def model():
    return MLP()


# ------------------------------------------------------- secure aggregation
def test_secure_agg_equals_plain_weighted_sum():
    rng = np.random.default_rng(0)
    U = rng.normal(0, 0.05, (5, 449))
    w = rng.integers(100, 1000, 5).astype(float)
    agg, masked, extra = secure_aggregate(U, w, round_seed=3)
    plain = (w / w.sum()) @ U
    assert np.abs(agg - plain).max() < 1e-4          # fixed-point rounding only
    assert extra == 5 * 4 * 32


def test_secure_agg_masks_hide_individual_updates():
    rng = np.random.default_rng(1)
    U = rng.normal(0, 0.05, (3, 200))
    _, masked, _ = secure_aggregate(U, np.ones(3), round_seed=0)
    # each masked view should look uniform on [0, 2^32): nowhere near the small encoded value
    frac_small = np.mean(masked.astype(np.float64) < 2 ** 20)
    assert frac_small < 0.01


def test_secure_federation_matches_plain_fedavg(net, model):
    a = run_federation(net, model, 3, seed=0, secure=True)
    b = run_federation(net, model, 3, seed=0)
    assert np.abs(a["theta"] - b["theta"]).max() < 1e-3


def test_secure_agg_rejects_per_client_defenses(net, model):
    with pytest.raises(ValueError):
        run_federation(net, model, 1, aggregator="trust", secure=True)


# ------------------------------------------------------------- DP + ledger
def test_dp_clipping_bound():
    rng = np.random.default_rng(0)
    g = rng.normal(0, 3, (64, 449))
    g[0] *= 1e-3                                     # one tiny gradient must stay untouched
    c = clip_per_example(g, 1.0)
    assert np.all(np.linalg.norm(c, axis=1) <= 1.0 + 1e-9)
    np.testing.assert_allclose(c[0], g[0])


def test_dp_update_bounded_without_noise(net, model):
    """With sigma=0 every step moves theta by at most lr * (|batch| * clip) / (q*n)."""
    h = net[0]
    cc = ClientConfig(epochs=1, lr=0.2, batch=64)
    th0 = model.init(0)
    th, steps, q = local_train(model, th0, h, cc, DPConfig(sigma=0.0, clip=0.5), np.random.default_rng(0))
    # loose bound: Poisson batch can exceed q*n; allow 2x expected batch per step
    bound = steps * cc.lr * 2 * 0.5
    assert np.linalg.norm(th - th0) <= bound


def test_ledger_monotonic_and_persists(tmp_path):
    path = str(tmp_path / "ledger.json")
    led = PrivacyLedger(path=path)
    eps = []
    for _ in range(4):
        led.record(0, 0.05, 1.1, 50)
        eps.append(led.epsilon(0))
    assert all(b > a for a, b in zip(eps, eps[1:]))
    led2 = PrivacyLedger(path=path)                  # "restart"
    assert led2.epsilon(0) == pytest.approx(eps[-1])
    assert led2.epsilon(1) == 0.0


def test_ledger_blocks_when_budget_exceeded(net, model):
    led = PrivacyLedger(default_limit=1.0)
    r = run_federation(net, model, 2, dp=DPConfig(1.1), ledger=led, seed=0)
    assert any(e["event"] == "budget_exhausted" for e in r["events"])
    for h in net:
        assert led.epsilon(h.hid) <= 1.0


def test_ledger_status_states():
    led = PrivacyLedger(limits={0: 10.0})
    assert led.status(0)["state"] == "ok"
    led.entries[0] = [[0.05, 0.6, 2000]]
    assert led.status(0)["state"] in ("warning", "exhausted")


def test_recommend_respects_budget():
    sweep = [{"sigma": 0.8, "rounds": 20, "eps_max": 20.0, "auc": 0.89},
             {"sigma": 1.5, "rounds": 20, "eps_max": 7.0, "auc": 0.88},
             {"sigma": 3.0, "rounds": 10, "eps_max": 2.0, "auc": 0.85}]
    assert recommend(sweep, 8)["config"]["sigma"] == 1.5
    assert recommend(sweep, 2.5)["config"]["sigma"] == 3.0
    r = recommend(sweep, 1.0)
    assert not r["feasible"] and r["config"] is None


# ----------------------------------------------------------- aggregation
@pytest.mark.parametrize("name", ["median", "trimmed_mean", "clip_fedavg"])
def test_robust_aggregators_ignore_one_outlier(name):
    rng = np.random.default_rng(0)
    honest = rng.normal(1.0, 0.05, (4, 50))
    U = np.vstack([honest, -100 * np.ones(50)])
    w = np.ones(5)
    if name == "clip_fedavg":
        w[-1] = 0.0                                  # clipping alone only bounds influence
    agg = aggregate(name, U, w)
    assert np.abs(agg - honest.mean(axis=0)).max() < 0.2
    fedavg = aggregate("fedavg", U, np.ones(5))
    assert np.abs(fedavg - honest.mean(axis=0)).max() > 10


def test_clip_bounds_outlier_influence():
    honest = np.ones((4, 10))
    U = np.vstack([honest, -1e6 * np.ones((1, 10))])
    agg = aggregate("clip_fedavg", U, np.ones(5))
    assert np.linalg.norm(agg) < np.linalg.norm(honest[0])  # attacker's norm capped at the median


def test_trust_engine_flags_poisoner(net, model):
    r = run_federation(net, model, 8, aggregator="trust", attack=AttackSpec("poison", (3,), 5.0), seed=0)
    last = r["trust"].history[-1]
    assert last[3]["action"] in ("flag", "quarantine")
    assert last[3]["score"] < min(last[i]["score"] for i in (0, 1, 2))


def test_trust_signals_compliance_rejects_nonfinite():
    U = np.random.default_rng(0).normal(size=(3, 5)); U[2, 0] = np.nan   # distinct rows: no duplicates
    for version in ("v1", "v2"):
        C, _, _ = TrustEngine(version=version).signals(U)
        assert C.tolist() == [1.0, 1.0, 0.0]


# ------------------------------------------------------------ attacks / MIA
def test_mia_near_chance_on_untrained_model(net, model):
    theta = model.init(0)
    mem = (np.vstack([h.X_train for h in net]), np.concatenate([h.y_train for h in net]))
    non = (np.vstack([h.X_test for h in net]), np.concatenate([h.y_test for h in net]))
    res = membership_inference(model, theta, mem, non, n_boot=100)
    assert abs(res["auc"] - 0.5) < 0.05
    assert res["auc_ci"][0] <= 0.5 <= res["auc_ci"][1] or not res["significant"]


def test_poison_breaks_fedavg_but_not_median(net, model):
    from medfed.analytics import metrics_at
    from medfed.data import make_common_test
    _, Xc, yc = make_common_test(0, n=1000)
    spec = AttackSpec("poison", (3,), 5.0)
    bad = run_federation(net, model, 6, attack=spec, seed=0)
    good = run_federation(net, model, 6, aggregator="median", attack=spec, seed=0)
    auc = lambda t: metrics_at(model.predict_proba(t, Xc), yc)["auc"]  # noqa: E731
    assert auc(good["theta"]) > auc(bad["theta"]) + 0.2


# ------------------------------------------------------------- governance
def _registry(model):
    reg = ModelRegistry()
    th = model.init(0)
    reg.register(th, {"val_loss": 0.6})
    reg.register(th + 0.01, {"val_loss": 0.5})
    reg.register(th + 5.0, {"val_loss": 2.0})
    return reg


def test_passport_verifies_and_detects_tampering(model):
    reg = _registry(model)
    p = build_passport(reg, 1, {"rounds": 3})
    theta = reg.versions[1]["theta"]
    assert verify_passport(p, theta) == {"signature_valid": True, "artifact_matches": True}
    t = dict(p); t["metrics"] = {"val_loss": 0.1}
    assert verify_passport(t, theta)["signature_valid"] is False
    t = dict(p); t["approval_status"] = "approved"
    assert verify_passport(t, theta)["signature_valid"] is False
    assert verify_passport(p, theta + 1e-3)["artifact_matches"] is False


def test_registry_flags_regression_and_rolls_back(model):
    reg = _registry(model)
    assert reg.flag_regressions() == ["v2"]
    assert reg.rollback() == "v1"
    assert reg.current == 1
    assert reg.audit[-1]["event"] == "rollback"


def test_guard_rejects_poisoned_rounds(net, model):
    r = run_federation(net, model, 6, attack=AttackSpec("poison", (3,), 5.0, start_round=3),
                       guard=True, seed=0)
    assert any(e["event"] == "guard_rollback" for e in r["events"])


# ------------------------------------------------------------- data hygiene
def test_hospitals_are_non_iid_and_disjoint(net):
    prev = [h.prevalence for h in net]
    assert max(prev) - min(prev) > 0.15
    for h in net:
        assert len(h.y_train) + len(h.y_val) + len(h.y_test) == h.profile.n


def test_accountant_convergence_warning_is_filtered(caplog):
    import logging
    from medfed.privacy import epsilon_for
    with caplog.at_level(logging.WARNING):
        eps = epsilon_for(64 / 1080, 0.5, 1000)
    assert np.isfinite(eps) and eps > 0
    assert not any("failed to converge" in r.getMessage() for r in caplog.records)
