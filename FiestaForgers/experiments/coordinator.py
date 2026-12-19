"""Distributed coordinator: federated training over HTTP against hospital nodes.

    # four nodes (or `docker compose up`)
    HOSPITAL_ID=0 uvicorn medfed.node:app --port 8101   ... ids 0-3, ports 8101-8104
    python experiments/coordinator.py --nodes http://localhost:8101 http://localhost:8102 \\
        http://localhost:8103 http://localhost:8104 --rounds 10 --aggregator trust

The coordinator only ever receives weight updates and aggregate counts; it uses
the same aggregation / trust code as the in-process simulation (medfed.fl,
medfed.trust). Writes results/distributed_run.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from medfed.analytics import BINS, from_counts, youden_threshold  # noqa: E402
from medfed.fl import aggregate  # noqa: E402
from medfed.model import MLP  # noqa: E402
from medfed.trust import TrustEngine  # noqa: E402


def run(clients: dict, rounds: int = 10, aggregator: str = "fedavg", seed: int = 0,
        dp_sigma: float | None = None, epochs: int = 3, timeout: float = 120.0) -> dict:
    """clients: {name: httpx.Client-like with .get/.post} (base_url set)."""
    model = MLP()
    theta = model.init(seed)
    info = {k: c.get("/info", timeout=timeout).json() for k, c in clients.items()}
    trust = TrustEngine() if aggregator == "trust" else None
    hist, events = [], []
    bytes_total = 0
    for r in range(1, rounds + 1):
        t0 = time.time()
        ids, U, wn = [], [], []
        body = {"theta": theta.tolist(), "round": r, "epochs": epochs, "seed": seed, "dp_sigma": dp_sigma}
        for k, c in clients.items():
            resp = c.post("/train", json=body, timeout=timeout)
            if resp.status_code == 409:
                events.append({"round": r, "node": k, **resp.json()["detail"]})
                continue
            resp.raise_for_status()
            d = resp.json()
            ids.append(d["hospital_id"]); U.append(np.asarray(d["update"])); wn.append(d["n"])
            bytes_total += len(json.dumps(body)) + len(resp.content)
        if len(U) < 2:
            events.append({"round": r, "event": "quorum_lost"})
            continue
        U = np.array(U); w = np.array(wn, dtype=float)
        actions = {}
        if trust is not None:
            tr = trust.step(r, ids, U, [i["hospital_id"] for i in info.values()])
            w = np.array([tr[i]["weight"] * w[j] for j, i in enumerate(ids)])
            actions = {i: tr[i]["action"] for i in ids}
            if w.sum() <= 0:
                w = np.array(wn, dtype=float)
        theta = theta + aggregate(aggregator, U, w)
        hist.append({"round": r, "participants": ids, "actions": actions, "seconds": time.time() - t0})

    # federated evaluation: threshold from pooled VAL histograms, metrics from pooled TEST counts
    pos, neg = np.zeros(BINS), np.zeros(BINS)
    for c in clients.values():
        d = c.post("/evaluate", json={"theta": theta.tolist(), "split": "val"}, timeout=timeout).json()
        pos += d["pos_hist"]; neg += d["neg_hist"]
    thr = youden_threshold(pos, neg)
    tot = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    pos, neg = np.zeros(BINS), np.zeros(BINS)
    loss, n = 0.0, 0
    for c in clients.values():
        d = c.post("/evaluate", json={"theta": theta.tolist(), "threshold": thr}, timeout=timeout).json()
        for k in tot:
            tot[k] += d["counts"][k]
        pos += d["pos_hist"]; neg += d["neg_hist"]; loss += d["loss_sum"]; n += d["n"]
    pooled = from_counts(tot)
    P, N = pos.sum(), neg.sum()
    pooled["auc_binned"] = float((pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / max(P * N, 1))
    ledgers = {k: c.get("/ledger", timeout=timeout).json() for k, c in clients.items()}
    return {"nodes": info, "rounds": rounds, "aggregator": aggregator, "dp_sigma": dp_sigma,
            "threshold": thr, "federated_holdout": pooled, "test_loss": loss / max(n, 1),
            "history": hist, "events": events, "bytes_over_http": bytes_total, "ledgers": ledgers,
            "theta_sha_prefix": __import__("hashlib").sha256(theta.astype(np.float32).tobytes()).hexdigest()[:16]}


def main():
    import httpx
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", nargs="+", default=os.environ.get("NODES", "").split() or None, required=False)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--aggregator", default="fedavg", choices=["fedavg", "median", "trimmed_mean",
                                                                 "clip_fedavg", "trust"])
    ap.add_argument("--dp-sigma", type=float, default=None)
    ap.add_argument("--wait", type=float, default=60, help="seconds to wait for nodes to come up")
    ap.add_argument("--out", default=os.path.join(os.environ.get("MEDFED_RESULTS_DIR") or os.path.join(ROOT, "results"),
                                                  "distributed_run.json"))
    a = ap.parse_args()
    if not a.nodes:
        ap.error("give --nodes URL ... or NODES env")
    clients = {u: httpx.Client(base_url=u) for u in a.nodes}
    t_end = time.time() + a.wait
    for u, c in clients.items():                      # wait for containers to start
        while True:
            try:
                c.get("/info", timeout=2).raise_for_status(); break
            except Exception:
                if time.time() > t_end:
                    raise SystemExit(f"node {u} not reachable")
                time.sleep(1)
    res = run(clients, a.rounds, a.aggregator, dp_sigma=a.dp_sigma)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    h = res["federated_holdout"]
    print(f"done: {len(res['nodes'])} nodes, {a.rounds} rounds, AUC(binned) {h['auc_binned']:.3f}, "
          f"F1 {h['f1']:.3f}, {res['bytes_over_http'] / 1e6:.2f} MB over HTTP -> {a.out}")


if __name__ == "__main__":
    main()
