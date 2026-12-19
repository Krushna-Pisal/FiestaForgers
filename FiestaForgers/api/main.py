"""MedFederate API (FastAPI).

    uvicorn api.main:app --reload

Read-only endpoints serve the pre-computed results/*.json; /run/attack runs a
short live federation (a few seconds) for the Attack Lab. All data is SYNTHETIC.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from medfed.analytics import DISCLAIMER, metrics_at  # noqa: E402
from medfed.attacks import ATTACK_KINDS, AttackSpec  # noqa: E402
from medfed.data import make_common_test, make_network  # noqa: E402
from medfed.fl import AGGREGATORS, ClientConfig, run_federation  # noqa: E402
from medfed.governance import verify_passport  # noqa: E402
from medfed.model import MLP  # noqa: E402
from medfed.privacy import PrivacyLedger  # noqa: E402
from medfed.trust import TrustEngine  # noqa: E402


def results_dir() -> str:
    return os.environ.get("MEDFED_RESULTS_DIR") or os.path.join(ROOT, "results")


def _load(name: str) -> dict:
    if not name.replace("_", "").isalnum():
        raise HTTPException(400, "invalid result name")
    path = os.path.join(results_dir(), f"{name}.json")
    if not os.path.exists(path):
        raise HTTPException(404, f"{name}.json not found - run `python experiments/run_all.py`")
    with open(path) as f:
        return json.load(f)


app = FastAPI(title="MedFederate API", version="0.1.0",
              description="Trust-aware, privacy-governed federated learning prototype. " + DISCLAIMER)


@app.get("/health")
def health():
    return {"status": "ok", "results_dir_exists": os.path.isdir(results_dir()), "disclaimer": DISCLAIMER}


@app.get("/results")
def list_results():
    d = results_dir()
    files = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []
    return {"results": files}


@app.get("/results/{name}")
def get_result(name: str):
    return _load(name)


# ------------------------------------------------------------------ attack lab
DEFENSES = {"fedavg": {}, "median": {}, "trimmed_mean": {}, "clip_fedavg": {}, "trust": {}, "trust_v1": {},
            "guard": {"guard": True}, "secure_agg": {"secure": True}}


class AttackRequest(BaseModel):
    attack: Literal[ATTACK_KINDS] = "poison"  # type: ignore[valid-type]
    defense: Literal[tuple(DEFENSES)] = "trust"  # type: ignore[valid-type]
    attacker: int = Field(3, ge=0, le=3, description="hospital index 0-3")
    rounds: int = Field(12, ge=2, le=40)
    scale: float = Field(5.0, gt=0, le=50)
    n_sybil: int = Field(2, ge=1, le=6)
    seed: int = Field(0, ge=0, le=1000)


@app.post("/run/attack")
def run_attack(req: AttackRequest):
    hs = make_network(4, req.seed)
    _, Xc, yc = make_common_test(req.seed, n=2000)
    model = MLP()
    if req.attack == "sybil":
        spec = AttackSpec("sybil", (), min(req.scale, 3.0), n_sybil=req.n_sybil)
    elif req.attack == "dropout":
        spec = AttackSpec("dropout", (req.attacker,), p_drop=0.5)
    else:
        spec = AttackSpec(req.attack, (req.attacker,) if req.attack != "none" else (), req.scale)
    kw = dict(DEFENSES[req.defense])
    agg = req.defense if req.defense in AGGREGATORS else "fedavg"
    if req.defense == "trust_v1":
        agg, kw = "trust", {"trust": TrustEngine(version="v1")}
    r = run_federation(hs, model, req.rounds, ClientConfig(), aggregator=agg, attack=spec,
                       seed=req.seed, eval_set=(Xc, yc), **kw)
    final = metrics_at(model.predict_proba(r["theta"], Xc), yc)
    trust = None
    if r["trust"] is not None and r["trust"].history:
        names = {h.hid: h.name for h in hs}
        trust = {names.get(int(k), f"sybil-{int(k) - 1000}"): v for k, v in r["trust"].history[-1].items()}
    return {
        "request": req.model_dump(),
        "hospitals": {h.hid: h.name for h in hs},
        "final": {k: final[k] for k in ("auc", "f1", "recall", "specificity")},
        "curve": [{"round": h["round"], "auc": h.get("auc"), "accepted": h.get("accepted"),
                   "actions": h.get("actions", {})} for h in r["history"]],
        "events": r["events"], "trust_last_round": trust,
        "note": "Trust scores are investigation signals, not proof of malice.",
    }


# ----------------------------------------------------------------------- ledger
def _ledger() -> tuple[PrivacyLedger, dict]:
    meta = _load("e8_ledger")
    limits = {int(k): v for k, v in
              ((hid, meta["limits"][name]) for hid, name in meta["hospitals"].items())}
    path = os.path.join(results_dir(), "ledger.json")
    if not os.path.exists(path):
        raise HTTPException(404, "ledger.json not found - run `python experiments/run_all.py --only E8`")
    return PrivacyLedger(limits=limits, path=path, warn_frac=meta.get("warn_frac", 0.8)), meta


@app.get("/ledger")
def ledger():
    led, meta = _ledger()
    return {"delta": led.delta, "sigma_used": meta.get("sigma"),
            "hospitals": {name: led.status(int(hid)) for hid, name in meta["hospitals"].items()}}


class ProjectRequest(BaseModel):
    hospital: int = Field(..., ge=0, le=3)
    sigma: float = Field(1.1, gt=0)
    rounds: int = Field(1, ge=1, le=100)
    batch: int = Field(64, ge=1)
    epochs: int = Field(3, ge=1)


@app.post("/ledger/project")
def ledger_project(req: ProjectRequest):
    """What-if: would `rounds` more rounds at `sigma` exceed this hospital's budget?
    Does NOT record anything."""
    led, meta = _ledger()
    n = make_network(4, 0)[req.hospital].n
    q = min(1.0, req.batch / n)
    steps = req.epochs * max(1, int(round(1 / q))) * req.rounds
    proj = led.projected(req.hospital, q, req.sigma, steps)
    lim = led.limit(req.hospital)
    return {"hospital": meta["hospitals"][str(req.hospital)], "current_epsilon": led.epsilon(req.hospital),
            "projected_epsilon": proj, "limit": lim, "would_exceed": lim is not None and proj > lim,
            "q": q, "steps": steps}


# --------------------------------------------------------------------- passport
@app.get("/passport")
def passport():
    p = _load("passport")
    path = os.path.join(results_dir(), "model_current.npy")
    theta = np.load(path) if os.path.exists(path) else None
    return {"passport": p, "verification": verify_passport(p, theta)}


@app.post("/passport/verify")
def passport_verify(p: dict):
    path = os.path.join(results_dir(), "model_current.npy")
    theta = np.load(path) if os.path.exists(path) else None
    return verify_passport(p, theta)
