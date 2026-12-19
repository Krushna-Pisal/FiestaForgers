"""Model governance: versioned registry, regression detection, rollback and a
signed Model Passport (HMAC-SHA256 over canonical JSON).

NOTE: HMAC is a SYMMETRIC signature - fine for a prototype / single trust
domain. A real deployment would use asymmetric signatures (e.g. Ed25519) with
keys held by each institution / an HSM.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time

import numpy as np

_DEMO_KEY = b"medfederate-demo-key-change-me"


def _key() -> bytes:
    return os.environ.get("MEDFED_SIGNING_KEY", "").encode() or _DEMO_KEY


def artifact_hash(theta: np.ndarray) -> str:
    return hashlib.sha256(theta.astype(np.float32).tobytes()).hexdigest()


class ModelRegistry:
    def __init__(self):
        self.versions: list[dict] = []
        self.current: int | None = None
        self.audit: list[dict] = []

    def register(self, theta, metrics: dict, parents=None, note: str = "") -> str:
        vid = len(self.versions)
        parent = self.current if parents is None else (parents[0] if parents else None)
        self.versions.append({"version": f"v{vid}", "theta": theta.copy(), "metrics": dict(metrics),
                              "hash": artifact_hash(theta), "parent": parent, "note": note,
                              "time": time.time(), "status": "validated"})
        self.current = vid
        self.audit.append({"event": "register", "version": f"v{vid}", "note": note})
        return f"v{vid}"

    def flag_regressions(self, tol: float = 0.10) -> list[str]:
        """Mark versions whose validation loss worsened > tol vs best previous."""
        flagged, best = [], np.inf
        for v in self.versions:
            vl = v["metrics"].get("val_loss")
            if vl is None:
                continue
            if vl > best * (1 + tol):
                v["status"] = "regression"
                flagged.append(v["version"])
            else:
                best = min(best, vl)
        return flagged

    def last_validated(self) -> int | None:
        ok = [i for i, v in enumerate(self.versions) if v["status"] == "validated"]
        return ok[-1] if ok else None

    def rollback(self, to: int | None = None, actor: str = "admin") -> str | None:
        to = self.last_validated() if to is None else to
        if to is None:
            return None
        self.current = to
        self.audit.append({"event": "rollback", "to": f"v{to}", "actor": actor})
        return f"v{to}"

    def summary(self) -> list[dict]:
        return [{k: v[k] for k in ("version", "hash", "parent", "status", "note", "metrics")}
                for v in self.versions]


def build_passport(registry: ModelRegistry, version: int, experiment: dict) -> dict:
    v = registry.versions[version]
    body = {"model_version": v["version"], "artifact_sha256": v["hash"], "metrics": v["metrics"],
            "experiment": experiment, "approval_status": "pending_human_review",
            "intended_use": "Research prototype on synthetic data; decision support only."}
    sig = hmac.new(_key(), json.dumps(body, sort_keys=True, default=float).encode(),
                   hashlib.sha256).hexdigest()
    return {**body, "signature_hmac_sha256": sig}


def verify_passport(passport: dict, theta: np.ndarray | None = None) -> dict:
    body = {k: v for k, v in passport.items() if k != "signature_hmac_sha256"}
    good = hmac.compare_digest(
        hmac.new(_key(), json.dumps(body, sort_keys=True, default=float).encode(),
                 hashlib.sha256).hexdigest(), passport.get("signature_hmac_sha256", ""))
    art = True if theta is None else artifact_hash(theta) == passport.get("artifact_sha256")
    return {"signature_valid": good, "artifact_matches": art}
