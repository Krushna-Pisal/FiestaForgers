"""Dynamic hospital trust engine.

Trust T_i = w1*C_i + w2*V_i + w3*P_i + w4*R_i, smoothed over rounds (EMA).

  C  protocol compliance   update is finite and not absurdly large
  V  update consistency    cosine similarity to the median of the OTHER updates.
                           v2 (default) "relative": scored against the cohort's own
                           cosine distribution (robust z-score), because once the
                           global model converges, honest non-IID hospitals pull in
                           different directions and ALL absolute cosines fall to ~0.
                           v1: the original clip(cos, 0, 1), kept for comparison.

v2 also (a) combines signals with a weighted GEOMETRIC mean (v1: arithmetic)
and (b) zeroes C for near-identical updates from distinct clients (sybils).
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
                 thresholds=(0.65, 0.5, 0.35), action_weights=(1.0, 0.5, 0.1, 0.0),
                 version: str = "v2", z_cut: float = 3.0, min_spread: float = 0.15,
                 dup_cos: float = 0.99, floor: float = 0.02, norm_width: float | None = None):
        if version not in ("v1", "v2"):
            raise ValueError(version)
        self.version = version
        self.dup_cos = dup_cos          # v2: near-identical updates from distinct clients
        self.floor = floor              # v2: geometric-mean floor so one 0 does not give log(0)
        # width of the log-norm-ratio bell for P; honest hospitals stay within ~1.3x of the median
        self.norm_width = norm_width if norm_width is not None else (0.9 if version == "v1" else 0.6)
        self.z_cut = z_cut              # robust z at which V reaches 0
        self.min_spread = min_spread    # floor on the cosine spread (few clients -> tiny MAD)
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

    def signals(self, U: np.ndarray):
        C, cos, P = self.raw_signals(U, self.norm_width)
        if self.version == "v1" or len(U) < 3:
            V = np.clip(cos, 0.0, 1.0)
        else:
            med = np.median(cos)
            spread = max(1.4826 * np.median(np.abs(cos - med)), self.min_spread)
            z = (cos - med) / spread                       # only LOW outliers are penalised
            V = np.clip(1.0 + np.minimum(z, 0.0) / self.z_cut, 0.0, 1.0)
        if self.version == "v2":
            C = C * (1.0 - self.duplicates(U, self.dup_cos))
        return C, V, P

    @staticmethod
    def duplicates(U: np.ndarray, thr: float = 0.99) -> np.ndarray:
        """1.0 for clients whose update is near-identical (cosine > thr) to another
        client's. Hospitals training on different patients never produce that;
        colluding / sybil clients copying one direction do."""
        n = np.linalg.norm(U, axis=1)
        ok = np.isfinite(U).all(axis=1) & (n > 1e-12)
        Z = np.where(ok[:, None], U / np.where(n > 1e-12, n, 1.0)[:, None], 0.0)
        S = np.nan_to_num(Z @ Z.T)
        np.fill_diagonal(S, -1.0)
        return (S.max(axis=1) > thr).astype(float) if len(U) > 1 else np.zeros(len(U))

    def combine(self, sig: np.ndarray) -> float:
        """v1: weighted arithmetic mean. v2: weighted geometric mean, so a single
        severe signal (e.g. a 10x update norm) cannot be averaged away."""
        if self.version == "v1":
            return float(self.w @ sig)
        w = self.w / self.w.sum()
        return float(np.exp(w @ np.log(np.maximum(sig, self.floor))))

    @staticmethod
    def raw_signals(U: np.ndarray, norm_width: float = 0.9):
        """C (compliance), raw cosine to the median of the others, P (norm behaviour)."""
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
            V[i] = float(U[i] @ ref / denom) if denom > 1e-12 else 0.0
        V = np.nan_to_num(V, nan=-1.0)                    # non-finite update -> maximally inconsistent
        ratio = np.maximum(norms, 1e-12) / med
        P = np.exp(-(np.log(ratio) ** 2) / (2 * norm_width ** 2))
        return C, V, P

    def step(self, rnd: int, ids: list[int], U: np.ndarray, all_ids: list[int]) -> dict:
        C, V, P = self.signals(U)
        out = {}
        for hid in all_ids:
            self.part[hid] = 0.7 * self.part.get(hid, 1.0) + 0.3 * (1.0 if hid in ids else 0.0)
        for j, hid in enumerate(ids):
            R = self.part[hid]
            raw = self.combine(np.array([C[j], V[j], P[j], R]))
            prev = self.score.get(hid, 0.8)
            s = self.ema * prev + (1 - self.ema) * raw
            self.score[hid] = s
            a = self._action(s)
            out[hid] = {"round": rnd, "score": s, "raw": raw, "C": float(C[j]), "V": float(V[j]),
                        "P": float(P[j]), "R": float(R), "action": ACTIONS[a], "weight": self.aw[a]}
        self.history.append(out)
        return out
