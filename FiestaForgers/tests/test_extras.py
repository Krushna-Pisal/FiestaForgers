"""Trust engine v2, calibration, client selection, hospital nodes, Flower port."""
import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from medfed.analytics import federated_calibration, reliability_counts  # noqa: E402
from medfed.attacks import AttackSpec  # noqa: E402
from medfed.data import make_network  # noqa: E402
from medfed.fl import RepresentationSelector, run_federation  # noqa: E402
from medfed.model import MLP  # noqa: E402
from medfed.node import make_app  # noqa: E402
from medfed.trust import TrustEngine  # noqa: E402


@pytest.fixture(scope="module")
def net():
    return make_network(4, seed=0)


# ------------------------------------------------------------- trust v2
def test_duplicates_detects_identical_updates_only():
    rng = np.random.default_rng(0)
    U = rng.normal(size=(5, 40))
    U[4] = U[3] * 1.0001
    assert TrustEngine.duplicates(U).tolist() == [0, 0, 0, 1, 1]


def test_relative_consistency_does_not_punish_uniformly_low_cosines():
    rng = np.random.default_rng(1)
    base = rng.normal(size=40)
    # four honest clients pulling in different directions (cosines all ~0)
    U = np.array([rng.normal(size=40) for _ in range(4)])
    _, V2, _ = TrustEngine(version="v2").signals(U)
    _, V1, _ = TrustEngine(version="v1").signals(U)
    assert V2.min() > 0.6 and V1.max() < 0.5
    # one client opposing a clear consensus is still singled out
    U = np.array([base + 0.1 * rng.normal(size=40) for _ in range(4)] + [-base])
    _, V2, _ = TrustEngine(version="v2").signals(U)
    assert V2[-1] < 0.1 and V2[:4].min() > 0.9


def test_v2_flags_sybils_and_spares_honest(net):
    m = MLP()
    r = run_federation(net, m, 8, aggregator="trust", attack=AttackSpec("sybil", (), 3.0, n_sybil=2), seed=0)
    last = r["trust"].history[-1]
    assert last[1000]["action"] in ("flag", "quarantine") and last[1001]["action"] in ("flag", "quarantine")
    assert all(last[i]["action"] == "accept" for i in range(4))


def test_v2_no_attack_keeps_everyone_accepted(net):
    r = run_federation(net, MLP(), 10, aggregator="trust", seed=0)
    acts = [a for rec in r["history"][3:] for a in rec["actions"].values()]
    assert acts.count("accept") / len(acts) > 0.9


def test_trust_version_validated():
    with pytest.raises(ValueError):
        TrustEngine(version="v3")


# ------------------------------------------------------------ calibration
def test_reliability_counts_sum_up():
    p = np.array([0.05, 0.15, 0.95, 0.99]); y = np.array([0, 0, 1, 1])
    c = reliability_counts(p, y)
    assert c["n"].sum() == 4 and c["sum_y"].sum() == 2 and c["n"][9] == 2


def test_perfectly_calibrated_has_low_ece(net):
    rng = np.random.default_rng(0)
    class H:  # noqa: N801 - tiny stand-in with only what the function reads
        name = "x"
        p = rng.random(20000)
        y_test = (rng.random(20000) < p).astype(float)
    r = federated_calibration([H], lambda h: h.p)
    assert r["ece"] < 0.02


# ------------------------------------------------------------ selection
def test_selector_picks_k_distinct_and_covers_everyone():
    hs = make_network(8, 0)
    sel = RepresentationSelector(hs, seed=0)
    seen = set()
    for r in range(1, 9):
        c = sel.select([h.hid for h in hs], 4, r)
        assert len(c) == len(set(c)) == 4
        seen |= set(c)
    assert seen == set(range(8))


def test_select_k_limits_participants():
    hs = make_network(6, 0)
    r = run_federation(hs, MLP(), 3, select_k=3, seed=0)
    assert all(len(h["participants"]) == 3 for h in r["history"])


# ------------------------------------------------------------ hospital node + coordinator
def test_node_never_returns_rows_and_validates_input():
    c = TestClient(make_app(1, seed=0))
    info = c.get("/info").json()
    assert info["name"] == "RuralHealth"
    th = MLP().init(0).tolist()
    r = c.post("/train", json={"theta": th, "round": 1}).json()
    assert set(r) == {"hospital_id", "update", "n", "steps", "q", "epsilon"}
    assert len(r["update"]) == len(th)
    e = c.post("/evaluate", json={"theta": th}).json()
    assert set(e) == {"hospital_id", "counts", "pos_hist", "neg_hist", "loss_sum", "n"}
    assert c.post("/train", json={"theta": [1.0], "round": 1}).status_code == 422
    import json
    raw = json.dumps({"theta": [float("nan")] * len(th), "round": 1})        # NaN is legal in Python's JSON
    r = c.post("/train", content=raw, headers={"content-type": "application/json"})
    assert r.status_code in (400, 422)


def test_node_ledger_refuses_when_budget_exhausted():
    c = TestClient(make_app(1, seed=0, eps_limit=2.0))
    th = MLP().init(0).tolist()
    codes = [c.post("/train", json={"theta": th, "round": r, "dp_sigma": 1.1}).status_code for r in range(1, 6)]
    assert 409 in codes
    assert c.get("/ledger").json()["epsilon"] <= 2.0


def test_coordinator_over_nodes_learns():
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from coordinator import run
    clients = {f"h{i}": TestClient(make_app(i, seed=0)) for i in range(4)}
    res = run(clients, rounds=4, aggregator="trust")
    assert res["federated_holdout"]["auc_binned"] > 0.8
    assert len(res["history"]) == 4


# ------------------------------------------------------------ Flower port (optional env)
def test_flower_weight_conversion_roundtrip():
    pytest.importorskip("torch")
    sys.path.insert(0, os.path.join(ROOT, "flower_port"))
    import torch
    from common import TorchMLP, get_weights, ndarrays_to_theta, set_weights, theta_to_ndarrays
    m = MLP(); th = m.init(3)
    net = TorchMLP(); set_weights(net, theta_to_ndarrays(th))
    assert np.abs(ndarrays_to_theta(get_weights(net)) - th).max() < 1e-6
    X = make_network(4, 0)[0].X_test[:50]
    with torch.no_grad():
        pt = torch.sigmoid(net(torch.tensor(X, dtype=torch.float32))).numpy()
    assert np.abs(pt - m.predict_proba(th, X)).max() < 1e-5
