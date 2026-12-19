"""Torch twin of medfed.model.MLP with lossless weight conversion."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medfed.data import D  # noqa: E402
from medfed.model import H, MLP  # noqa: E402


class TorchMLP(nn.Module):
    """Same architecture as medfed.model.MLP: d -> h (tanh) -> 1 logit."""

    def __init__(self, d: int = D, h: int = H):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, 1)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x))).squeeze(-1)


def theta_to_ndarrays(theta: np.ndarray, d: int = D, h: int = H) -> list[np.ndarray]:
    """medfed flat theta -> [fc1.weight, fc1.bias, fc2.weight, fc2.bias] (torch layout)."""
    W1, b1, W2, b2 = MLP(d, h)._unpack(np.asarray(theta, dtype=float))
    return [W1.T.astype(np.float32), b1.astype(np.float32), W2[None, :].astype(np.float32),
            np.array([b2], dtype=np.float32)]


def ndarrays_to_theta(arrs: list[np.ndarray]) -> np.ndarray:
    w1, b1, w2, b2 = [np.asarray(a, dtype=float) for a in arrs]
    return np.concatenate([w1.T.ravel(), b1, w2.ravel(), b2.ravel()])


def set_weights(net: nn.Module, arrs):
    sd = {k: torch.tensor(np.asarray(v)) for k, v in zip(net.state_dict().keys(), arrs)}
    net.load_state_dict(sd, strict=True)


def get_weights(net: nn.Module) -> list[np.ndarray]:
    return [v.detach().cpu().numpy().copy() for v in net.state_dict().values()]
