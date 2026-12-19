"""Attack laboratory.

Poisoning-side attacks are applied inside the federation loop (see fl.py):
  poison     sign-flipped, scaled update (model poisoning)
  noise      random large update
  labelflip  client trains on flipped labels
  freerider  returns ~zero update (no real training)
  dropout    client randomly disconnects
  sybil      k fake colluding clients push the same poisoned direction

Privacy-side attack: loss-threshold membership inference (Yeom et al.).
We always report AUC against the 0.5 chance baseline with a bootstrap CI, since
AUC > 0.5 is only meaningful relative to chance and sampling noise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

ATTACK_KINDS = ("none", "poison", "noise", "labelflip", "freerider", "dropout", "sybil")


@dataclass
class AttackSpec:
    kind: str = "none"
    clients: tuple = ()          # indices of compromised hospitals
    scale: float = 5.0
    start_round: int = 0
    p_drop: float = 0.5
    n_sybil: int = 0


def corrupt_update(spec: AttackSpec, honest_update: np.ndarray, rng) -> np.ndarray:
    if spec.kind == "poison":
        return -spec.scale * honest_update
    if spec.kind == "noise":
        return rng.normal(0, spec.scale * (np.linalg.norm(honest_update) / np.sqrt(len(honest_update))),
                          honest_update.shape)
    if spec.kind == "freerider":
        return rng.normal(0, 1e-4, honest_update.shape)
    return honest_update


def membership_inference(model, theta, members, nonmembers, n_boot: int = 200, seed: int = 0) -> dict:
    """Loss-threshold attack. members/nonmembers = (X, y). Score = -loss."""
    Xm, ym = members
    Xn, yn = nonmembers
    s = np.concatenate([-model.per_example_loss(theta, Xm, ym), -model.per_example_loss(theta, Xn, yn)])
    lab = np.concatenate([np.ones(len(ym)), np.zeros(len(yn))])
    auc = float(roc_auc_score(lab, s))
    # attacker advantage = max(TPR - FPR) over thresholds
    order = np.argsort(-s)
    tp = np.cumsum(lab[order]) / lab.sum()
    fp = np.cumsum(1 - lab[order]) / (1 - lab).sum()
    adv = float(np.max(tp - fp))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(lab), len(lab))
        if lab[idx].min() == lab[idx].max():
            continue
        boots.append(roc_auc_score(lab[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"auc": auc, "advantage": adv, "auc_ci": [float(lo), float(hi)],
            "n_members": int(len(ym)), "n_nonmembers": int(len(yn)),
            "significant": bool(lo > 0.5)}
