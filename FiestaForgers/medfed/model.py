"""Small MLP (1 hidden layer, tanh) in NumPy with exact PER-EXAMPLE gradients.

Per-example gradients are what DP-SGD needs (clip each example, then add
noise). Doing it in NumPy keeps the prototype dependency-light and makes the
privacy mechanism fully transparent and testable.
"""
from __future__ import annotations

import numpy as np

from .data import D

H = 32


class MLP:
    def __init__(self, d: int = D, h: int = H):
        self.d, self.h = d, h
        self.n_params = d * h + h + h + 1

    def init(self, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        W1 = rng.normal(0, 1 / np.sqrt(self.d), (self.d, self.h))
        W2 = rng.normal(0, 1 / np.sqrt(self.h), self.h)
        return np.concatenate([W1.ravel(), np.zeros(self.h), W2, [0.0]])

    def _unpack(self, th):
        d, h = self.d, self.h
        W1 = th[: d * h].reshape(d, h)
        b1 = th[d * h: d * h + h]
        W2 = th[d * h + h: d * h + 2 * h]
        b2 = th[-1]
        return W1, b1, W2, b2

    def forward(self, th, X):
        W1, b1, W2, b2 = self._unpack(th)
        a = np.tanh(X @ W1 + b1)
        logit = a @ W2 + b2
        return a, logit

    def predict_proba(self, th, X):
        _, logit = self.forward(th, X)
        return 1 / (1 + np.exp(-np.clip(logit, -30, 30)))

    def per_example_loss(self, th, X, y):
        p = np.clip(self.predict_proba(th, X), 1e-7, 1 - 1e-7)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    def per_example_grads(self, th, X, y):
        """Return (B, n_params) matrix of gradients of BCE loss."""
        W1, b1, W2, b2 = self._unpack(th)
        a, logit = self.forward(th, X)
        p = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
        dl = p - y                                   # (B,)
        gW2 = dl[:, None] * a                        # (B,h)
        gb2 = dl[:, None]                            # (B,1)
        da = dl[:, None] * W2[None, :] * (1 - a ** 2)  # (B,h)
        gW1 = X[:, :, None] * da[:, None, :]         # (B,d,h)
        return np.concatenate([gW1.reshape(len(y), -1), da, gW2, gb2], axis=1)
