"""Flower client = one hospital. Local training in PyTorch; with --dp-sigma,
DP-SGD via Opacus (per-example clipping, Poisson sampling, RDP accountant).

    python flower_port/client.py --hospital 0 --server 127.0.0.1:8080 [--dp-sigma 1.5]
"""
from __future__ import annotations

import argparse
import warnings

import flwr as fl
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common import TorchMLP, get_weights, set_weights  # noqa: E402  (sys.path set in common)
from medfed.analytics import counts, score_hist  # noqa: E402
from medfed.data import make_network  # noqa: E402

warnings.filterwarnings("ignore")


class HospitalClient(fl.client.NumPyClient):
    def __init__(self, hid: int, seed: int, dp_sigma: float | None, clip: float, epochs: int,
                 lr: float, batch: int, delta: float = 1e-5):
        self.h = make_network(4, seed)[hid]            # rows stay inside this process
        self.hid, self.dp_sigma, self.clip, self.delta = hid, dp_sigma, clip, delta
        self.epochs, self.lr, self.batch = epochs, lr, batch
        self.net = TorchMLP()
        X = torch.tensor(self.h.X_train, dtype=torch.float32)
        y = torch.tensor(self.h.y_train, dtype=torch.float32)
        self.loader = DataLoader(TensorDataset(X, y), batch_size=batch, shuffle=True)
        torch.manual_seed(seed * 100 + hid)
        # Build the (private) training stack ONCE; Opacus must not wrap a model twice,
        # and one PrivacyEngine accumulates the accountant over all rounds.
        self.opt = torch.optim.SGD(self.net.parameters(), lr=lr)
        self.model, self.train_loader, self.engine = self.net, self.loader, None
        if dp_sigma:
            from opacus import PrivacyEngine
            self.engine = PrivacyEngine(accountant="rdp")
            self.model, self.opt, self.train_loader = self.engine.make_private(
                module=self.net, optimizer=self.opt, data_loader=self.loader,
                noise_multiplier=dp_sigma, max_grad_norm=clip, poisson_sampling=True)

    def fit(self, parameters, config):
        set_weights(self.net, parameters)              # self.net is the module inside the DP wrapper
        loss_fn = torch.nn.BCEWithLogitsLoss()
        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in self.train_loader:
                if len(yb) == 0:
                    continue
                self.opt.zero_grad()
                loss_fn(self.model(xb), yb).backward()
                self.opt.step()
        eps = self.engine.get_epsilon(self.delta) if self.engine else None
        return get_weights(self.net), self.h.n, {"hid": self.hid,
                                                 "epsilon": float(eps) if eps is not None else -1.0}

    def evaluate(self, parameters, config):
        set_weights(self.net, parameters)
        with torch.no_grad():
            logit = self.net(torch.tensor(self.h.X_test, dtype=torch.float32)).numpy()
        p = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
        y = self.h.y_test
        loss = float(-np.mean(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1))))
        c = counts(p, y, float(config.get("threshold", 0.5)))
        pos, neg = score_hist(p, y)
        return loss, len(y), {"hid": self.hid, **c, "pos": pos.tobytes(), "neg": neg.tobytes()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hospital", type=int, required=True)
    ap.add_argument("--server", default="127.0.0.1:8080")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dp-sigma", type=float, default=None)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    client = HospitalClient(a.hospital, a.seed, a.dp_sigma, a.clip, a.epochs, a.lr, a.batch)
    fl.client.start_client(server_address=a.server, client=client.to_client())


if __name__ == "__main__":
    main()
