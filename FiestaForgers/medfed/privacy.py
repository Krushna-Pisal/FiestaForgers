"""Privacy engine.

1. DP-SGD configuration (clip + Gaussian noise, Poisson sampling).
2. PrivacyLedger: per-hospital cumulative epsilon from a vetted RDP accountant
   (Google `dp-accounting`). Persistable, so restarting does not reset spend.
3. Secure-aggregation SIMULATION using pairwise additive masking over
   fixed-point integers mod 2^32 (Bonawitz-style masking, without the
   secret-sharing dropout recovery). Labelled as a simulation everywhere.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

import numpy as np
from dp_accounting import dp_event, rdp


class _AlphaConvergenceFilter(logging.Filter):
    """dp-accounting logs a WARNING whenever a fractional RDP order fails to
    converge (common for small sigma). The accountant already EXCLUDES that order,
    so the reported epsilon stays a valid (slightly looser) upper bound. The
    message is harmless but floods experiment logs, so drop only that message."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "failed to converge" not in record.getMessage()


logging.getLogger("absl").addFilter(_AlphaConvergenceFilter())


@dataclass
class DPConfig:
    sigma: float = 1.0       # noise multiplier
    clip: float = 1.0        # per-example gradient clipping norm
    delta: float = 1e-5


def epsilon_for(q: float, sigma: float, steps: int, delta: float = 1e-5) -> float:
    """Epsilon of `steps` Poisson-subsampled Gaussian steps (RDP accountant)."""
    if sigma <= 0 or steps <= 0:
        return float("inf") if sigma <= 0 else 0.0
    acc = rdp.RdpAccountant()
    acc.compose(dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(sigma)), int(steps))
    return float(acc.get_epsilon(delta))


class PrivacyLedger:
    """Tracks privacy spend per hospital across ALL rounds and experiments."""

    def __init__(self, limits: dict | None = None, delta: float = 1e-5, path: str | None = None,
                 default_limit: float | None = None, warn_frac: float = 0.8):
        self.delta = delta
        self.limits = dict(limits or {})
        self.default_limit = default_limit
        self.warn_frac = warn_frac
        self.path = path
        self.entries: dict[int, list[list[float]]] = {}   # hid -> [[q, sigma, steps], ...]
        if path and os.path.exists(path):
            with open(path) as f:
                self.entries = {int(k): v for k, v in json.load(f)["entries"].items()}

    def limit(self, hid):
        return self.limits.get(hid, self.default_limit)

    def _eps(self, entries) -> float:
        if not entries:
            return 0.0
        acc = rdp.RdpAccountant()
        for q, s, n in entries:
            acc.compose(dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(s)), int(n))
        return float(acc.get_epsilon(self.delta))

    def epsilon(self, hid) -> float:
        return self._eps(self.entries.get(hid, []))

    def projected(self, hid, q, sigma, steps) -> float:
        return self._eps(self.entries.get(hid, []) + [[q, sigma, steps]])

    def would_exceed(self, hid, q, sigma, steps) -> bool:
        lim = self.limit(hid)
        return lim is not None and self.projected(hid, q, sigma, steps) > lim

    def record(self, hid, q, sigma, steps):
        lst = self.entries.setdefault(hid, [])
        if lst and lst[-1][0] == q and lst[-1][1] == sigma:
            lst[-1][2] += steps                # merge identical segments
        else:
            lst.append([q, sigma, steps])
        if self.path:
            self.save()

    def status(self, hid) -> dict:
        eps, lim = self.epsilon(hid), self.limit(hid)
        state = "ok"
        if lim is not None:
            state = "exhausted" if eps >= lim else "warning" if eps >= self.warn_frac * lim else "ok"
        return {"hospital": hid, "epsilon": eps, "limit": lim,
                "remaining": None if lim is None else max(0.0, lim - eps), "state": state,
                "steps": int(sum(e[2] for e in self.entries.get(hid, [])))}

    def save(self):
        with open(self.path, "w") as f:
            json.dump({"delta": self.delta, "entries": self.entries}, f)


# --------------------------------------------------------------------------
# Privacy-utility auto-tuner
# --------------------------------------------------------------------------
def recommend(sweep: list[dict], eps_max: float, metric: str = "auc") -> dict:
    """Pick the configuration with the best utility whose WORST-hospital epsilon
    stays within eps_max. `sweep` rows come from the measured privacy-utility
    sweep (experiments E2): each has 'sigma', 'rounds', 'eps_max' (max over
    hospitals, mean over seeds) and the utility metric (mean over seeds).

    Returns {"feasible": bool, "config": row | None, "reason": str}. Nothing is
    extrapolated: only measured configurations can be recommended."""
    ok = [r for r in sweep if r["eps_max"] <= eps_max]
    if not ok:
        tightest = min(sweep, key=lambda r: r["eps_max"]) if sweep else None
        return {"feasible": False, "config": None, "eps_target": eps_max,
                "reason": ("no measured configuration meets the budget; the most private one "
                           f"measured spends eps={tightest['eps_max']:.2f}") if tightest else "empty sweep"}
    best = max(ok, key=lambda r: (r[metric], -r["eps_max"]))
    return {"feasible": True, "config": best, "eps_target": eps_max,
            "reason": f"best mean {metric} among {len(ok)} measured configs within the budget"}


# --------------------------------------------------------------------------
# Secure aggregation (SIMULATION)
# --------------------------------------------------------------------------
MOD = 2 ** 32
SCALE = 2 ** 16


def _encode(x: np.ndarray) -> np.ndarray:
    return np.mod(np.round(x * SCALE).astype(np.int64), MOD).astype(np.uint64)


def _decode_sum(s: np.ndarray) -> np.ndarray:
    s = s.astype(np.int64)
    s = np.where(s >= MOD // 2, s - MOD, s)
    return s.astype(float) / SCALE


def secure_aggregate(updates: np.ndarray, weights: np.ndarray, round_seed: int = 0):
    """Aggregate weighted updates so the server only ever sees masked vectors.

    Each client i sends  enc(w_i * u_i) + sum_{j>i} PRG(s_ij) - sum_{j<i} PRG(s_ji)  (mod 2^32).
    Masks cancel pairwise in the sum. Returns (aggregate, masked_views, bytes_extra).

    SIMULATION CAVEATS: pairwise seeds are drawn from one RNG (a real system
    uses Diffie-Hellman key agreement); no secret sharing, so a client dropping
    AFTER masking forces the round to restart with the surviving set.
    """
    k, P = updates.shape
    w = weights / weights.sum()
    masked = np.zeros((k, P), dtype=np.uint64)
    for i in range(k):
        masked[i] = _encode(w[i] * updates[i])
    for i in range(k):
        for j in range(i + 1, k):
            seed = (round_seed * 1_000_003 + i * 10_007 + j) & 0xFFFFFFFF
            mask = np.random.default_rng(seed).integers(0, MOD, P, dtype=np.uint64)
            masked[i] = (masked[i] + mask) % MOD
            masked[j] = (masked[j] + MOD - mask) % MOD
    total = masked.sum(axis=0, dtype=np.uint64) % MOD
    agg = _decode_sum(total)
    handshake_bytes = k * (k - 1) * 32          # pairwise key agreement messages
    return agg, masked, handshake_bytes
