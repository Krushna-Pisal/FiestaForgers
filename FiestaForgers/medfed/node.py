"""Hospital node: one hospital as its own HTTP service (one container each).

The node generates / holds its own (synthetic) patient rows and NEVER returns
them. It exposes only:
  GET  /info       public metadata (name, training-set size)
  POST /train      global weights in  -> weight UPDATE out (optionally DP-SGD,
                   recorded in this node's own privacy ledger, which can refuse)
  POST /evaluate   global weights in  -> confusion counts + score histograms
  GET  /ledger     this node's privacy spend

Run one node:   HOSPITAL_ID=0 uvicorn medfed.node:app --port 8101
The coordinator is experiments/coordinator.py.
"""
from __future__ import annotations

import os

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .analytics import counts, score_hist
from .data import make_network
from .fl import ClientConfig, local_train
from .model import MLP
from .privacy import DPConfig, PrivacyLedger


class TrainRequest(BaseModel):
    theta: list[float]
    round: int = Field(..., ge=1)
    epochs: int = Field(3, ge=1, le=50)
    lr: float = Field(0.2, gt=0, le=5)
    batch: int = Field(64, ge=1)
    mu: float = Field(0.0, ge=0)
    dp_sigma: float | None = Field(None, gt=0)
    dp_clip: float = Field(1.0, gt=0)
    seed: int = 0


class EvalRequest(BaseModel):
    theta: list[float]
    threshold: float = Field(0.5, ge=0, le=1)
    split: str = Field("test", pattern="^(val|test)$")


def make_app(hid: int, seed: int = 0, n_hospitals: int = 4, eps_limit: float | None = None,
             ledger_path: str | None = None) -> FastAPI:
    # Each node builds ONLY its own slice of the simulated network.
    hosp = make_network(max(n_hospitals, hid + 1), seed)[hid]
    model = MLP()
    ledger = PrivacyLedger(default_limit=eps_limit, path=ledger_path)
    app = FastAPI(title=f"MedFederate node: {hosp.name}")

    def theta_of(v):
        th = np.asarray(v, dtype=float)
        if th.shape != (model.n_params,) or not np.isfinite(th).all():
            raise HTTPException(422, f"theta must be {model.n_params} finite floats")
        return th

    @app.get("/info")
    def info():
        return {"hospital_id": hid, "name": hosp.name, "n_train": hosp.n, "n_params": model.n_params}

    @app.post("/train")
    def train(req: TrainRequest):
        th = theta_of(req.theta)
        cc = ClientConfig(req.epochs, req.lr, req.batch, req.mu)
        dp = DPConfig(req.dp_sigma, req.dp_clip) if req.dp_sigma else None
        if dp is not None:
            q = min(1.0, cc.batch / hosp.n)
            steps = cc.epochs * max(1, int(round(1 / q)))
            if ledger.would_exceed(hid, q, dp.sigma, steps):
                raise HTTPException(409, {"event": "budget_exhausted", "epsilon": ledger.epsilon(hid),
                                          "limit": ledger.limit(hid)})
        rng = np.random.default_rng(req.seed * 7919 + req.round * 131 + hid)
        new, steps, q = local_train(model, th, hosp, cc, dp, rng)
        if dp is not None:
            ledger.record(hid, q, dp.sigma, steps)
        return {"hospital_id": hid, "update": (new - th).tolist(), "n": hosp.n, "steps": steps, "q": q,
                "epsilon": ledger.epsilon(hid) if dp is not None else None}

    @app.post("/evaluate")
    def evaluate(req: EvalRequest):
        th = theta_of(req.theta)
        X, y = (hosp.X_test, hosp.y_test) if req.split == "test" else (hosp.X_val, hosp.y_val)
        p = model.predict_proba(th, X)
        pos, neg = score_hist(p, y)
        loss = float(model.per_example_loss(th, X, y).sum())
        return {"hospital_id": hid, "counts": counts(p, y, req.threshold), "pos_hist": pos.tolist(),
                "neg_hist": neg.tolist(), "loss_sum": loss, "n": int(len(y))}

    @app.get("/ledger")
    def get_ledger():
        return ledger.status(hid)

    return app


def _from_env() -> FastAPI:
    lim = os.environ.get("EPS_LIMIT")
    return make_app(int(os.environ.get("HOSPITAL_ID", "0")), int(os.environ.get("SEED", "0")),
                    int(os.environ.get("N_HOSPITALS", "4")), float(lim) if lim else None,
                    os.environ.get("LEDGER_PATH") or None)


app = _from_env() if os.environ.get("HOSPITAL_ID") is not None else None
