"""Federated learning engine (simulation of a coordinator + N hospitals).

Raw patient rows never leave a Hospital object: the coordinator only receives
weight UPDATES (optionally DP-noised, optionally masked by secure aggregation).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .analytics import metrics_at
from .attacks import AttackSpec, corrupt_update
from .model import MLP
from .privacy import DPConfig, PrivacyLedger, secure_aggregate
from .trust import TrustEngine

AGGREGATORS = ("fedavg", "fedprox", "median", "trimmed_mean", "clip_fedavg", "trust")


@dataclass
class ClientConfig:
    epochs: int = 3
    lr: float = 0.2
    batch: int = 64
    mu: float = 0.0          # FedProx proximal weight


def clip_per_example(g: np.ndarray, clip: float) -> np.ndarray:
    """Scale each row (one example's gradient) to L2 norm <= clip (DP-SGD)."""
    norms = np.linalg.norm(g, axis=1)
    return g * np.minimum(1.0, clip / np.maximum(norms, 1e-12))[:, None]


def local_train(model: MLP, theta_g, hosp, cc: ClientConfig, dp: DPConfig | None, rng,
                label_flip: bool = False):
    """Local training. With dp: DP-SGD (Poisson sampling, per-example clipping,
    Gaussian noise). Returns (new_theta, steps, sampling_rate q)."""
    X, y = hosp.X_train, hosp.y_train
    if label_flip:
        y = 1 - y
    n = len(y)
    q = min(1.0, cc.batch / n)
    steps = cc.epochs * max(1, int(round(1 / q)))
    th = theta_g.copy()
    for _ in range(steps):
        if dp is not None:
            idx = np.where(rng.random(n) < q)[0]
            if len(idx):
                g = clip_per_example(model.per_example_grads(th, X[idx], y[idx]), dp.clip)
                gsum = g.sum(axis=0)
            else:
                gsum = np.zeros_like(th)
            gsum = gsum + rng.normal(0, dp.sigma * dp.clip, th.shape)
            grad = gsum / (q * n)
        else:
            idx = rng.choice(n, size=min(cc.batch, n), replace=False)
            grad = model.per_example_grads(th, X[idx], y[idx]).mean(axis=0)
        if cc.mu > 0:
            grad = grad + cc.mu * (th - theta_g)
        th = th - cc.lr * grad
    return th, steps, q


def aggregate(name: str, U: np.ndarray, w: np.ndarray, beta: float = 0.2) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if name in ("fedavg", "fedprox"):
        return (w / w.sum()) @ U
    if name == "median":
        return np.median(U, axis=0)
    if name == "trimmed_mean":
        k = len(U)
        t = max(1, int(np.ceil(beta * k))) if k >= 3 else 0
        S = np.sort(U, axis=0)
        return S[t: k - t].mean(axis=0)
    if name in ("clip_fedavg", "trust"):
        norms = np.linalg.norm(U, axis=1)
        cap = np.median(norms)
        U = U * np.minimum(1.0, cap / np.maximum(norms, 1e-12))[:, None]
        if w.sum() <= 0:
            return np.zeros(U.shape[1])
        return (w / w.sum()) @ U
    raise ValueError(name)


def _quantize_int8(u: np.ndarray) -> np.ndarray:
    s = np.max(np.abs(u)) / 127 or 1.0
    return np.round(u / s).clip(-127, 127) * s


def pooled_val_loss(model, hospitals, theta) -> float:
    """Aggregate-only scalar: each hospital shares its validation loss + count."""
    tot = sum(len(h.y_val) for h in hospitals)
    return float(sum(model.per_example_loss(theta, h.X_val, h.y_val).sum() for h in hospitals) / tot)


def run_federation(hospitals, model: MLP, rounds: int = 20, cc: ClientConfig | None = None,
                   dp: DPConfig | None = None, aggregator: str = "fedavg",
                   attack: AttackSpec | None = None, secure: bool = False,
                   ledger: PrivacyLedger | None = None, seed: int = 0, quantize: bool = False,
                   eval_set=None, guard: bool = False, guard_tol: float = 0.10,
                   trust: TrustEngine | None = None, theta0=None, registry=None,
                   prox_mu: float | None = None, select_k: int | None = None,
                   selector=None) -> dict:
    cc = cc or ClientConfig()
    if aggregator == "fedprox" and cc.mu == 0:
        cc = ClientConfig(cc.epochs, cc.lr, cc.batch, prox_mu if prox_mu is not None else 0.05)
    attack = attack or AttackSpec()
    if secure and aggregator not in ("fedavg", "fedprox"):
        raise ValueError("Secure aggregation hides individual updates, so per-client robust "
                         "aggregation / trust scoring cannot run on top of it (see docs).")
    if aggregator == "trust" and trust is None:
        trust = TrustEngine()
    theta = model.init(seed) if theta0 is None else theta0.copy()
    P = model.n_params
    hist, events = [], []
    bytes_total = 0
    t_start = time.time()
    last_loss = pooled_val_loss(model, hospitals, theta)
    if registry is not None:
        registry.register(theta, {"round": 0, "val_loss": last_loss}, parents=[], note="init")
    all_ids = [h.hid for h in hospitals]

    for r in range(1, rounds + 1):
        rng = np.random.default_rng(seed * 7919 + r)
        t0 = time.time()
        active = []
        for h in hospitals:
            if attack.kind == "dropout" and h.hid in attack.clients and r >= attack.start_round \
                    and rng.random() < attack.p_drop:
                events.append({"round": r, "hospital": h.hid, "event": "dropout"})
                continue
            if dp is not None and ledger is not None:
                q = min(1.0, cc.batch / h.n)
                steps = cc.epochs * max(1, int(round(1 / q)))
                if ledger.would_exceed(h.hid, q, dp.sigma, steps):
                    events.append({"round": r, "hospital": h.hid, "event": "budget_exhausted",
                                   "epsilon": ledger.epsilon(h.hid), "limit": ledger.limit(h.hid)})
                    continue
            active.append(h)
        if select_k is not None and len(active) > select_k:
            chosen = set(selector.select([h.hid for h in active], select_k, r)) if selector is not None \
                else set(rng.choice([h.hid for h in active], select_k, replace=False).tolist())
            active = [h for h in active if h.hid in chosen]
        if len(active) < 2:
            events.append({"round": r, "event": "quorum_lost"})
            hist.append({"round": r, "skipped": True})
            continue

        ids, U, wn, evil = [], [], [], []
        for h in active:
            is_bad = h.hid in attack.clients and r >= attack.start_round and attack.kind != "none"
            th, steps, q = local_train(model, theta, h, cc, dp, rng,
                                       label_flip=(is_bad and attack.kind == "labelflip"))
            u = th - theta
            if is_bad and attack.kind in ("poison", "noise", "freerider"):
                u = corrupt_update(attack, u, rng)
            if dp is not None and ledger is not None and not (is_bad and attack.kind == "freerider"):
                ledger.record(h.hid, q, dp.sigma, steps)
            ids.append(h.hid); U.append(u); wn.append(h.n); evil.append(is_bad)
        honest = [u for u, e in zip(U, evil) if not e] or U
        if attack.kind == "sybil" and attack.n_sybil > 0 and r >= attack.start_round:
            direction = -attack.scale * np.mean(honest, axis=0)
            for s in range(attack.n_sybil):
                ids.append(1000 + s); U.append(direction.copy()); wn.append(int(np.mean(wn))); evil.append(True)
        U = np.array(U); wn = np.array(wn, dtype=float)
        if quantize:
            U = np.array([_quantize_int8(u) for u in U])

        k = len(U)
        up = (P + 4) if quantize else P * 4
        bytes_round = k * (P * 4 + up)
        round_actions = {}
        if secure:
            agg, _, hs = secure_aggregate(U, wn, round_seed=seed * 131 + r)
            bytes_round += hs
        else:
            w = wn.copy()
            if aggregator == "trust":
                real = [j for j, i in enumerate(ids)]
                tr = trust.step(r, ids, U, all_ids + [i for i in ids if i >= 1000])
                w = np.array([tr[i]["weight"] * wn[j] for j, i in enumerate(ids)])
                round_actions = {i: tr[i]["action"] for i in ids}
                if w.sum() <= 0:
                    w = wn.copy()
            agg = aggregate(aggregator, U, w)
        cand = theta + agg

        accepted = True
        if guard:
            cl = pooled_val_loss(model, hospitals, cand)
            if not np.isfinite(cl) or cl > last_loss * (1 + guard_tol):
                accepted = False
                events.append({"round": r, "event": "guard_rollback", "candidate_val_loss": float(cl),
                               "kept_val_loss": float(last_loss)})
        if accepted:
            theta = cand
            last_loss = pooled_val_loss(model, hospitals, theta)
            if registry is not None:
                registry.register(theta, {"round": r, "val_loss": last_loss},
                                  parents=None, note=f"round {r}")
        bytes_total += bytes_round
        rec = {"round": r, "participants": ids, "val_loss": float(last_loss), "bytes": int(bytes_round),
               "seconds": time.time() - t0, "accepted": accepted, "actions": round_actions,
               "evil_ids": [i for i, e in zip(ids, evil) if e]}
        if eval_set is not None:
            m = metrics_at(model.predict_proba(theta, eval_set[0]), eval_set[1])
            rec.update({"f1": m["f1"], "auc": m["auc"], "recall": m["recall"], "acc": m["acc"]})
        hist.append(rec)

    return {"theta": theta, "history": hist, "events": events, "bytes_total": int(bytes_total),
            "seconds": time.time() - t_start, "trust": trust, "ledger": ledger}


class RepresentationSelector:
    """Server-side, representation-aware client selection.

    Uses ONLY what hospitals release once at enrolment: Laplace-noised,
    small-cell-suppressed histograms (age, and outcome counts). Each round it
    greedily picks k hospitals whose pooled histogram is closest (Jensen-Shannon)
    to the whole network's, starting from the most "stale" hospital so nobody is
    starved. Random selection is the baseline."""

    def __init__(self, hospitals, eps: float = 1.0, seed: int = 0, stale_weight: float = 0.02):
        from .analytics import shared_hist
        rng = np.random.default_rng(seed)
        self.h = {}
        for h in hospitals:
            age = shared_hist(h.raw_train[:, 0], 25, 90, bins=12, eps=eps, rng=rng)
            lab = np.maximum(np.bincount(h.y_train.astype(int), minlength=2)
                             + rng.laplace(0, 1 / eps, 2), 0)
            # outcome mix scaled to the same mass as the age histogram, so both count equally
            self.h[h.hid] = np.concatenate([age, lab / max(lab.sum(), 1) * age.sum()])
        self.target = sum(self.h.values())
        self.last = {hid: 0 for hid in self.h}
        self.stale_weight = stale_weight
        self.counts = {hid: 0 for hid in self.h}

    @staticmethod
    def _js(a, b):
        from scipy.spatial.distance import jensenshannon
        return float(jensenshannon(a + 1e-6, b + 1e-6) ** 2)

    def divergence(self, ids) -> float:
        """JS divergence between a cohort's pooled histogram and the network's."""
        return self._js(sum(self.h[c] for c in ids), self.target)

    def select(self, candidates, k, rnd):
        pool = list(candidates)
        first = max(pool, key=lambda c: (rnd - self.last[c], -c))
        chosen = [first]; pool.remove(first)
        while len(chosen) < k and pool:
            cur = sum(self.h[c] for c in chosen)
            best = min(pool, key=lambda c: self._js(cur + self.h[c], self.target)
                       - self.stale_weight * (rnd - self.last[c]))
            chosen.append(best); pool.remove(best)
        for c in chosen:
            self.last[c] = rnd; self.counts[c] += 1
        return chosen


def train_local_only(hospital, model: MLP, rounds: int, cc: ClientConfig, seed: int = 0, theta0=None):
    """Local-only baseline: same total optimisation budget, no communication."""
    theta = model.init(seed) if theta0 is None else theta0.copy()
    for r in range(1, rounds + 1):
        rng = np.random.default_rng(seed * 7919 + r + 17 * hospital.hid)
        theta, _, _ = local_train(model, theta, hospital, cc, None, rng)
    return theta
