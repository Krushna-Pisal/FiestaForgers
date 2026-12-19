"""Dynamic hospital trust engine.

Trust T_i = w1*C_i + w2*V_i + w3*P_i + w4*R_i, smoothed over rounds (EMA).

  C  protocol compliance   update is finite and not absurdly large
  V  update consistency    cosine similarity to the median of the OTHER updates
  P  update behaviour      update norm close to the cohort's typical norm
  R  reliability           participation history

IMPORTANT: scores are INVESTIGATION SIGNALS, not proof of malice. A legitimately
unusual hospital (e.g. an older rural population) can score lower; the
experiments report this false-positive rate explicitly. Policy is configurable:
accept / down-weight / flag-for-review / quarantine-pending-review.
Needs plaintext updates, so it cannot run under secure aggregation.
"""
from __future__ import annotations

import numpy as np

ACTIONS = ("accept", "downweight", "flag", "quarantine")


class TrustEngine:
    def __init__(self, weights=(0.2, 0.35, 0.3, 0.15), ema=0.5,
                 thresholds=(0.65, 0.5, 0.35), action_weights=(1.0, 0.5, 0.1, 0.0)):
        self.w = np.array(weights, dtype=float)
        self.ema = ema
        self.thr = thresholds
        self.aw = action_weights
        self.score: dict[int, float] = {}
        self.part: dict[int, float] = {}
        self.history: list[dict] = []

    def _action(self, s: float) -> int:
        a, b, c = self.thr
        return 0 if s >= a else 1 if s >= b else 2 if s >= c else 3

    @staticmethod
    def signals(U: np.ndarray):
        k = len(U)
        norms = np.linalg.norm(U, axis=1)
        finite = np.isfinite(U).all(axis=1)
        med = np.median(norms[finite]) if finite.any() else 1.0
        med = max(med, 1e-9)
        C = (finite & (norms <= 10 * med)).astype(float)
        V = np.zeros(k)
        for i in range(k):
            others = np.delete(U, i, axis=0)
            ref = np.median(others, axis=0) if len(others) >= 2 else others.mean(axis=0)
            denom = np.linalg.norm(U[i]) * np.linalg.norm(ref)
            cos = float(U[i] @ ref / denom) if denom > 1e-12 else 0.0
            V[i] = min(max(cos, 0.0), 1.0)
        ratio = np.maximum(norms, 1e-12) / med
        P = np.exp(-(np.log(ratio) ** 2) / (2 * 0.9 ** 2))
        return C, V, P

    def step(self, rnd: int, ids: list[int], U: np.ndarray, all_ids: list[int]) -> dict:
        C, V, P = self.signals(U)
        out = {}
        for hid in all_ids:
            self.part[hid] = 0.7 * self.part.get(hid, 1.0) + 0.3 * (1.0 if hid in ids else 0.0)
        for j, hid in enumerate(ids):
            R = self.part[hid]
            raw = float(self.w @ np.array([C[j], V[j], P[j], R]))
            prev = self.score.get(hid, 0.8)
            s = self.ema * prev + (1 - self.ema) * raw
            self.score[hid] = s
            a = self._action(s)
            out[hid] = {"round": rnd, "score": s, "raw": raw, "C": float(C[j]), "V": float(V[j]),
                        "P": float(P[j]), "R": float(R), "action": ACTIONS[a], "weight": self.aw[a]}
        self.history.append(out)
        return out
