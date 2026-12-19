"""Flower server whose aggregation reuses medfed's trust engine + aggregators.

    python flower_port/server.py --rounds 10 --aggregator trust --out results/flower_run.json
"""
from __future__ import annotations

import argparse
import json
import warnings

import flwr as fl
import numpy as np
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from common import ndarrays_to_theta, theta_to_ndarrays  # noqa: E402
from medfed.analytics import BINS, from_counts  # noqa: E402
from medfed.fl import aggregate  # noqa: E402
from medfed.model import MLP  # noqa: E402
from medfed.trust import TrustEngine  # noqa: E402

warnings.filterwarnings("ignore")


class MedFedStrategy(fl.server.strategy.FedAvg):
    """FedAvg transport; aggregation = medfed.fl.aggregate (+ TrustEngine weights)."""

    def __init__(self, theta0, aggregator="fedavg", n_clients=4, **kw):
        super().__init__(fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=n_clients,
                         min_evaluate_clients=n_clients, min_available_clients=n_clients,
                         initial_parameters=ndarrays_to_parameters(theta_to_ndarrays(theta0)), **kw)
        self.theta = np.asarray(theta0, dtype=float)
        self.aggregator = aggregator
        self.trust = TrustEngine() if aggregator == "trust" else None
        self.log = {"rounds": [], "evaluation": []}

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}
        ids, U, wn, eps = [], [], [], {}
        for _, res in results:
            th = ndarrays_to_theta(parameters_to_ndarrays(res.parameters))
            hid = int(res.metrics["hid"])
            ids.append(hid); U.append(th - self.theta); wn.append(res.num_examples)
            if res.metrics.get("epsilon", -1) >= 0:
                eps[hid] = float(res.metrics["epsilon"])
        order = np.argsort(ids)
        ids = [ids[i] for i in order]; U = np.array([U[i] for i in order]); w = np.array(wn, float)[order]
        actions = {}
        if self.trust is not None:
            tr = self.trust.step(server_round, ids, U, ids)
            w = np.array([tr[i]["weight"] * w[j] for j, i in enumerate(ids)])
            actions = {i: tr[i]["action"] for i in ids}
            if w.sum() <= 0:
                w = np.array(wn, float)[order]
        self.theta = self.theta + aggregate(self.aggregator, U, w)
        self.log["rounds"].append({"round": server_round, "participants": ids, "actions": actions,
                                   "epsilon": eps, "failures": len(failures)})
        return ndarrays_to_parameters(theta_to_ndarrays(self.theta)), {}

    def aggregate_evaluate(self, server_round, results, failures):
        tot = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        pos, neg = np.zeros(BINS), np.zeros(BINS)
        loss, n = 0.0, 0
        for _, r in results:
            for k in tot:
                tot[k] += int(r.metrics[k])
            pos += np.frombuffer(r.metrics["pos"], dtype=np.int64)
            neg += np.frombuffer(r.metrics["neg"], dtype=np.int64)
            loss += r.loss * r.num_examples; n += r.num_examples
        m = from_counts(tot)
        P, N = pos.sum(), neg.sum()
        m["auc_binned"] = float((pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / max(P * N, 1))
        m["loss"] = loss / max(n, 1)
        self.log["evaluation"].append({"round": server_round, **m})
        return m["loss"], {"auc_binned": m["auc_binned"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--aggregator", default="fedavg", choices=["fedavg", "median", "trimmed_mean",
                                                                 "clip_fedavg", "trust"])
    ap.add_argument("--address", default="0.0.0.0:8080")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    strat = MedFedStrategy(MLP().init(a.seed), a.aggregator)
    fl.server.start_server(server_address=a.address, config=fl.server.ServerConfig(num_rounds=a.rounds),
                           strategy=strat)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"framework": f"flwr {fl.__version__}", "aggregator": a.aggregator, "rounds": a.rounds,
                       **strat.log, "theta": strat.theta.tolist()}, f, indent=1, default=float)


if __name__ == "__main__":
    main()
