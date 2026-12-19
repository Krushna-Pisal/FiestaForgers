"""Run every MedFederate experiment and write results/*.json.

    python experiments/run_all.py                # full run, seeds 0 1 2
    python experiments/run_all.py --quick        # 1 seed, fewer rounds (CI / tests)
    python experiments/run_all.py --only E2 E4   # subset

Every number shown in the dashboard / README is read from these files.
All data is SYNTHETIC; see CLAUDE.md "Honest limitations".
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from medfed import __version__  # noqa: E402
from medfed.analytics import (DISCLAIMER, consensus_report, drift_level, drift_report,  # noqa: E402
                              federated_calibration, federated_holdout, federated_importance,
                              federated_threshold,
                              metrics_at)
from medfed.attacks import AttackSpec, membership_inference  # noqa: E402
from medfed.data import make_common_test, make_network  # noqa: E402
from medfed.fl import (ClientConfig, RepresentationSelector, local_train, run_federation,  # noqa: E402
                       train_local_only)
from medfed.governance import ModelRegistry, build_passport, verify_passport  # noqa: E402
from medfed.model import MLP  # noqa: E402
from medfed.privacy import DPConfig, PrivacyLedger, recommend  # noqa: E402
from medfed.trust import TrustEngine  # noqa: E402

RESULTS = os.environ.get("MEDFED_RESULTS_DIR") or os.path.join(ROOT, "results")
ATTACKER = 3            # MediPlus plays the compromised hospital in E4/E9


# ----------------------------------------------------------------- helpers
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def save(name: str, obj: dict):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{name}.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f, indent=1)
    os.replace(tmp, path)
    print(f"  -> results/{name}.json")


def ms(values) -> dict:
    """mean / std / per-seed values."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {"mean": None, "std": None, "values": []}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "values": v.tolist()}


def common_eval(model, theta, common):
    m = metrics_at(model.predict_proba(theta, common[1]), common[2])
    return {k: m[k] for k in ("auc", "f1", "recall", "specificity", "acc", "ece")}


def pooled_hospital(hospitals):
    """Centralised REFERENCE only: pools rows, which the real system never does."""
    X = np.vstack([h.X_train for h in hospitals])
    y = np.concatenate([h.y_train for h in hospitals])
    return SimpleNamespace(hid=99, X_train=X, y_train=y, n=len(y))


def fine_tune(model, theta, hosp, epochs, cc, seed):
    rng = np.random.default_rng(seed * 31 + hosp.hid)
    th, _, _ = local_train(model, theta, hosp, ClientConfig(epochs, cc.lr, cc.batch), None, rng)
    return th


# -------------------------------------------------------------------- E1
def e1_baselines(cfg):
    print("E1 baselines: local vs FedAvg vs FedProx vs centralised vs personalised")
    model, cc, R = MLP(), ClientConfig(), cfg.rounds
    per_seed = []
    curves = {"fedavg": [], "fedprox": [], "centralized": [], "local": []}
    for seed in cfg.seeds:
        hs = make_network(4, seed)
        common = make_common_test(seed)
        row = {"seed": seed, "methods": {}, "own_test": {}}
        # local-only (one model per hospital)
        loc = {h.hid: train_local_only(h, model, R, cc, seed) for h in hs}
        for h in hs:
            row["methods"][f"local:{h.name}"] = common_eval(model, loc[h.hid], common)
        # federated
        fa = run_federation(hs, model, R, cc, seed=seed, eval_set=(common[1], common[2]))
        fp = run_federation(hs, model, R, cc, aggregator="fedprox", seed=seed,
                            eval_set=(common[1], common[2]))
        row["methods"]["fedavg"] = common_eval(model, fa["theta"], common)
        row["methods"]["fedprox"] = common_eval(model, fp["theta"], common)
        curves["fedavg"].append([hh["auc"] for hh in fa["history"]])
        curves["fedprox"].append([hh["auc"] for hh in fp["history"]])
        # centralised REFERENCE (pools rows - never done by the real system).
        # It takes ~3x more SGD steps per round than one client and overfits late, so
        # we report it both early-stopped on pooled validation loss and at the fixed budget.
        pool = pooled_hospital(hs)
        Xv = np.vstack([h.X_val for h in hs]); yv = np.concatenate([h.y_val for h in hs])
        th = model.init(seed); c_curve = []; best = (np.inf, th, 0)
        for r in range(1, R + 1):
            th, _, _ = local_train(model, th, pool, cc, None, np.random.default_rng(seed * 7919 + r))
            c_curve.append(common_eval(model, th, common)["auc"])
            vl = float(model.per_example_loss(th, Xv, yv).mean())
            if vl < best[0]:
                best = (vl, th.copy(), r)
        row["methods"]["centralized_reference"] = common_eval(model, best[1], common)
        row["methods"]["centralized_fixed_budget"] = common_eval(model, th, common)
        row["centralized_best_round"] = best[2]
        curves["centralized"].append(c_curve)
        # local-only curve for the smallest hospital (RuralHealth) for E5
        small = min(hs, key=lambda h: h.n)
        th = model.init(seed); l_curve = []
        for r in range(1, R + 1):
            th, _, _ = local_train(model, th, small, cc, None,
                                   np.random.default_rng(seed * 7919 + r + 17 * small.hid))
            l_curve.append(common_eval(model, th, common)["auc"])
        curves["local"].append(l_curve)
        # per-hospital OWN test set: local vs federated vs personalised fine-tune
        thr = federated_threshold(hs, model, fa["theta"])
        for h in hs:
            pers = fine_tune(model, fa["theta"], h, 1, cc, seed)
            own = lambda t: metrics_at(model.predict_proba(t, h.X_test), h.y_test, thr)  # noqa: E731
            row["own_test"][h.name] = {k: {m: own(t)[m] for m in ("auc", "f1", "recall")}
                                       for k, t in (("local", loc[h.hid]), ("fedavg", fa["theta"]),
                                                    ("personalized", pers))}
        row["federated_holdout"] = federated_holdout(hs, model, fa["theta"], thr)["pooled"]
        row["federated_threshold"] = thr
        row["bytes_fedavg"] = fa["bytes_total"]
        per_seed.append(row)

    names = per_seed[0]["methods"].keys()
    summary = {n: {k: ms([s["methods"][n][k] for s in per_seed]) for k in ("auc", "f1", "recall", "ece")}
               for n in names}
    local_auc = [np.mean([v["auc"] for k, v in s["methods"].items() if k.startswith("local:")])
                 for s in per_seed]
    summary["local_mean"] = {"auc": ms(local_auc),
                             "f1": ms([np.mean([v["f1"] for k, v in s["methods"].items()
                                                if k.startswith("local:")]) for s in per_seed])}
    hospitals = per_seed[0]["own_test"].keys()
    own = {h: {m: {k: ms([s["own_test"][h][m][k] for s in per_seed]) for k in ("auc", "f1", "recall")}
               for m in ("local", "fedavg", "personalized")} for h in hospitals}
    gain = ms([s["methods"]["fedavg"]["auc"] - la for s, la in zip(per_seed, local_auc)])
    save("e1_baselines", {
        "description": "Common balanced test set (synthetic). Centralised = pooled rows, REFERENCE ONLY.",
        "config": {"rounds": R, "seeds": cfg.seeds, "epochs": cc.epochs, "lr": cc.lr, "batch": cc.batch},
        "summary": summary, "own_test": own, "fedavg_minus_local_auc": gain, "per_seed": per_seed})
    return curves


# -------------------------------------------------------------------- E2
def e2_privacy_utility(cfg):
    print("E2 privacy-utility sweep")
    model, cc = MLP(), ClientConfig()
    rows, raw = [], []
    for sigma in cfg.sigmas:
        for R in cfg.dp_rounds:
            per = []
            for seed in cfg.seeds:
                hs = make_network(4, seed); common = make_common_test(seed)
                led = PrivacyLedger()
                r = run_federation(hs, model, R, cc, dp=DPConfig(sigma, 1.0), ledger=led, seed=seed)
                m = common_eval(model, r["theta"], common)
                eps = {h.name: led.epsilon(h.hid) for h in hs}
                per.append({"seed": seed, **m, "eps": eps})
            row = {"sigma": sigma, "rounds": R,
                   "auc": float(np.mean([p["auc"] for p in per])),
                   "auc_std": float(np.std([p["auc"] for p in per])),
                   "f1": float(np.mean([p["f1"] for p in per])),
                   "f1_std": float(np.std([p["f1"] for p in per])),
                   "eps_max": float(np.mean([max(p["eps"].values()) for p in per])),
                   "eps_min": float(np.mean([min(p["eps"].values()) for p in per])),
                   "eps_by_hospital": {k: float(np.mean([p["eps"][k] for p in per])) for k in per[0]["eps"]}}
            rows.append(row); raw.append({"sigma": sigma, "rounds": R, "per_seed": per})
            print(f"  sigma={sigma} R={R}: auc={row['auc']:.3f} eps_max={row['eps_max']:.2f}")
    # non-private reference at the longest round count
    R = max(cfg.dp_rounds)
    ref = [common_eval(model, run_federation(make_network(4, s), model, R, cc, seed=s)["theta"],
                       make_common_test(s)) for s in cfg.seeds]
    targets = cfg.eps_targets
    save("e2_privacy_utility", {
        "description": ("DP-SGD per hospital (Poisson sampling, clip=1.0, delta=1e-5). Epsilon from the "
                        "dp-accounting RDP accountant; record-level guarantee per hospital."),
        "delta": 1e-5, "clip": 1.0, "sweep": rows,
        "non_private": {"rounds": R, "auc": ms([x["auc"] for x in ref]), "f1": ms([x["f1"] for x in ref])},
        "recommendations": [recommend(rows, t) for t in targets],
        "raw": raw})


# -------------------------------------------------------------------- E3
def e3_membership_inference(cfg):
    print("E3 membership inference (small hospitals, long training)")
    model = MLP()
    cc = ClientConfig(epochs=cfg.mia_epochs, batch=16)
    settings = [("no_dp", None)] + [(f"dp_sigma_{s}", s) for s in cfg.mia_sigmas]
    out = {k: [] for k, _ in settings}
    out["local_only"] = []
    for seed in cfg.seeds:
        hs = make_network(4, seed, n_scale=cfg.mia_scale)
        mem = (np.vstack([h.X_train for h in hs]), np.concatenate([h.y_train for h in hs]))
        non = (np.vstack([h.X_test for h in hs]), np.concatenate([h.y_test for h in hs]))
        common = make_common_test(seed)
        for name, sigma in settings:
            led = PrivacyLedger() if sigma else None
            r = run_federation(hs, model, cfg.mia_rounds, cc, dp=DPConfig(sigma) if sigma else None,
                               ledger=led, seed=seed)
            res = membership_inference(model, r["theta"], mem, non, seed=seed)
            res["utility_auc"] = common_eval(model, r["theta"], common)["auc"]
            res["eps_max"] = max(led.epsilon(h.hid) for h in hs) if led else None
            res["seed"] = seed
            out[name].append(res)
        # local-only model of the smallest hospital = worst case for memorisation
        h = min(hs, key=lambda x: x.n)
        th = train_local_only(h, model, cfg.mia_rounds, cc, seed)
        res = membership_inference(model, th, (h.X_train, h.y_train), (h.X_test, h.y_test), seed=seed)
        res["utility_auc"] = common_eval(model, th, common)["auc"]; res["seed"] = seed
        res["hospital"] = h.name
        out["local_only"].append(res)
    summary = {k: {"auc": ms([x["auc"] for x in v]), "advantage": ms([x["advantage"] for x in v]),
                   "utility_auc": ms([x["utility_auc"] for x in v]),
                   "eps_max": ms([x["eps_max"] for x in v]) if v[0].get("eps_max") is not None else None,
                   "significant_seeds": int(sum(x["significant"] for x in v)), "n_seeds": len(v)}
               for k, v in out.items()}
    for k, v in summary.items():
        print(f"  {k}: MIA auc={v['auc']['mean']:.3f} significant in {v['significant_seeds']}/{v['n_seeds']}")
    save("e3_membership_inference", {
        "description": ("Loss-threshold membership inference (Yeom et al.). Members = training rows, "
                        "non-members = held-out rows from the same hospitals. Chance = 0.5. 'significant' "
                        "= bootstrap 95% CI lower bound > 0.5. Settings chosen to make overfitting likely."),
        "config": {"n_scale": cfg.mia_scale, "epochs": cfg.mia_epochs, "rounds": cfg.mia_rounds,
                   "batch": 16, "sigmas": cfg.mia_sigmas},
        "summary": summary, "per_seed": out})


# -------------------------------------------------------------------- E4
ATTACKS = {
    "none": AttackSpec("none"),
    "poison": AttackSpec("poison", (ATTACKER,), 5.0),
    "noise": AttackSpec("noise", (ATTACKER,), 5.0),
    "labelflip": AttackSpec("labelflip", (ATTACKER,)),
    "freerider": AttackSpec("freerider", (ATTACKER,)),
    "sybil": AttackSpec("sybil", (), 3.0, n_sybil=2),
    "dropout": AttackSpec("dropout", (1, 2), p_drop=0.5),
}
DEFENSES = {
    "fedavg": dict(aggregator="fedavg"),
    "median": dict(aggregator="median"),
    "trimmed_mean": dict(aggregator="trimmed_mean"),
    "clip_fedavg": dict(aggregator="clip_fedavg"),
    "trust": dict(aggregator="trust"),                       # trust engine v2 (default)
    "trust_v1": dict(aggregator="trust", trust_version="v1"),  # original engine, for comparison
    "guard": dict(aggregator="fedavg", guard=True),
    "secure_agg": dict(aggregator="fedavg", secure=True),
}


def detection_stats(history, attack_kind):
    """Per (round, client) decisions of the trust engine. Dropout clients are
    unreliable, not malicious, so they count as honest here."""
    tp = fn = fp = tn = dw_honest = n_honest = 0
    per_client = {}
    for rec in history:
        if rec.get("skipped") or not rec.get("actions"):
            continue
        evil = set() if attack_kind == "dropout" else set(rec["evil_ids"])
        for cid, act in rec["actions"].items():
            cid = int(cid)
            flagged = act in ("flag", "quarantine")
            pc = per_client.setdefault(cid, {"rounds": 0, "flagged": 0, "downweighted": 0})
            pc["rounds"] += 1; pc["flagged"] += flagged; pc["downweighted"] += act == "downweight"
            if cid in evil:
                tp += flagged; fn += not flagged
            else:
                fp += flagged; tn += not flagged
                n_honest += 1; dw_honest += act == "downweight"
    return {"detection_rate": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "honest_downweight_rate": dw_honest / n_honest if n_honest else None,
            "per_client": per_client}


def e4_attack_matrix(cfg):
    print("E4 attack x defense matrix")
    model, cc, R = MLP(), ClientConfig(), cfg.rounds
    cells, trust_detail = {}, {}
    for a_name, spec in ATTACKS.items():
        for d_name, kw in DEFENSES.items():
            aucs, f1s, rb, det = [], [], [], []
            for seed in cfg.seeds:
                hs = make_network(4, seed); common = make_common_test(seed)
                kw2 = dict(kw)
                if "trust_version" in kw2:
                    kw2["trust"] = TrustEngine(version=kw2.pop("trust_version"))
                r = run_federation(hs, model, R, cc, attack=spec, seed=seed, **kw2)
                m = common_eval(model, r["theta"], common)
                aucs.append(m["auc"]); f1s.append(m["f1"])
                rb.append(sum(e["event"] == "guard_rollback" for e in r["events"]))
                if d_name.startswith("trust"):
                    d = detection_stats(r["history"], a_name)
                    d["final_scores"] = {int(k): v["score"] for k, v in r["trust"].history[-1].items()}
                    d["final_actions"] = {int(k): v["action"] for k, v in r["trust"].history[-1].items()}
                    det.append(d)
            cell = {"auc": ms(aucs), "f1": ms(f1s), "guard_rollbacks": ms(rb)}
            if det:
                cell["detection_rate"] = ms([d["detection_rate"] for d in det])
                cell["false_positive_rate"] = ms([d["false_positive_rate"] for d in det])
                cell["honest_downweight_rate"] = ms([d["honest_downweight_rate"] for d in det])
                trust_detail.setdefault(d_name, {})[a_name] = det
            cells.setdefault(a_name, {})[d_name] = cell
        print(f"  {a_name:10s} " + " ".join(f"{d}={cells[a_name][d]['auc']['mean']:.3f}" for d in DEFENSES))
    hs0 = make_network(4, 0)
    save("e4_attack_matrix", {
        "description": ("Final AUC on the common test set. Attacker = hospital "
                        f"{ATTACKER} ({hs0[ATTACKER].name}); sybil = 2 fake clients pushing -3x the honest "
                        "mean; dropout = hospitals 1,2 drop with p=0.5 (unreliable, not malicious). "
                        "Trust detection counts 'flag'/'quarantine' per (round, client). Secure aggregation "
                        "hides individual updates, so no per-client defense can run under it. 'trust' = engine "
                        "v2 (relative consistency, geometric combination, duplicate-update check); 'trust_v1' = "
                        "the original engine."),
        "attacks": {k: vars(v) for k, v in ATTACKS.items()}, "defenses": list(DEFENSES),
        "hospitals": {h.hid: h.name for h in hs0}, "config": {"rounds": R, "seeds": cfg.seeds},
        "matrix": cells, "trust_detail": trust_detail})


# ------------------------------------------------------------------- E4b
def e4b_trust_holdout(cfg):
    """v2 was designed after looking at E4 seeds 0-2, so evaluate it on seeds it
    never saw and on subtler attacks it was not tuned for."""
    print("E4b trust engine v1 vs v2 on held-out seeds / unseen attacks")
    model, cc, R = MLP(), ClientConfig(), cfg.rounds
    seeds = [s + 100 for s in cfg.seeds]
    cases = {"none": AttackSpec("none"),
             "poison_x5": AttackSpec("poison", (ATTACKER,), 5.0),
             "poison_x2 (subtle)": AttackSpec("poison", (ATTACKER,), 2.0),
             "noise_x2 (subtle)": AttackSpec("noise", (ATTACKER,), 2.0),
             "labelflip": AttackSpec("labelflip", (ATTACKER,)),
             "sybil_x3": AttackSpec("sybil", (), 3.0, n_sybil=3),
             "poison_x2 by RuralHealth": AttackSpec("poison", (1,), 2.0),
             "dropout": AttackSpec("dropout", (1, 2), p_drop=0.5)}
    rows = []
    for name, spec in cases.items():
        for version in ("v1", "v2"):
            det, aucs = [], []
            for seed in seeds:
                hs = make_network(4, seed); common = make_common_test(seed)
                r = run_federation(hs, model, R, cc, aggregator="trust", attack=spec, seed=seed,
                                   trust=TrustEngine(version=version))
                det.append(detection_stats(r["history"], spec.kind))
                aucs.append(common_eval(model, r["theta"], common)["auc"])
            rows.append({"attack": name, "version": version, "auc": ms(aucs),
                         **{k: ms([d[k] for d in det]) if det[0][k] is not None else None
                            for k in ("detection_rate", "false_positive_rate", "honest_downweight_rate")}})
            dr = rows[-1]["detection_rate"]
            det_s = "n/a" if dr is None else f"{dr['mean']:.2f}"
            print(f"  {name:26s} {version}: det={det_s} honest_dw={rows[-1]['honest_downweight_rate']['mean']:.2f}")
    save("e4b_trust_holdout", {
        "description": ("Trust engine v2 was designed after inspecting E4 (seeds 0-2). Here both versions run on "
                        f"held-out seeds {seeds} and on attacks not used during design (2x poison/noise, 3 sybils, "
                        "a poisoning RuralHealth). Detection = flag/quarantine per (round, client)."),
        "seeds": seeds, "rounds": R, "rows": rows})


# -------------------------------------------------------------------- E5
def e5_convergence(cfg, curves):
    print("E5 convergence curves")
    model, cc, R = MLP(), ClientConfig(), cfg.rounds
    extra = {"dp_sigma_1.5": [], "fedavg_under_poison": [], "trust_under_poison": []}
    loss = {"fedavg": [], "dp_sigma_1.5": []}
    for seed in cfg.seeds:
        hs = make_network(4, seed); common = make_common_test(seed); ev = (common[1], common[2])
        r = run_federation(hs, model, R, cc, dp=DPConfig(1.5), seed=seed, eval_set=ev)
        extra["dp_sigma_1.5"].append([h["auc"] for h in r["history"]])
        loss["dp_sigma_1.5"].append([h["val_loss"] for h in r["history"]])
        r = run_federation(hs, model, R, cc, seed=seed, eval_set=ev)
        loss["fedavg"].append([h["val_loss"] for h in r["history"]])
        for agg in ("fedavg", "trust"):
            r = run_federation(hs, model, R, cc, aggregator=agg, attack=ATTACKS["poison"], seed=seed, eval_set=ev)
            extra[f"{agg}_under_poison"].append([h["auc"] for h in r["history"]])
    allc = {**(curves or {}), **extra}
    agg = lambda c: {"mean": np.mean(c, axis=0).tolist(), "std": np.std(c, axis=0).tolist()}  # noqa: E731
    save("e5_convergence", {
        "description": "Per-round AUC on the common test set (mean/std over seeds). 'local' = smallest hospital alone.",
        "rounds": list(range(1, R + 1)),
        "auc": {k: agg(v) for k, v in allc.items() if v},
        "pooled_val_loss": {k: agg(v) for k, v in loss.items()}})


# -------------------------------------------------------------------- E6
def e6_communication_scalability(cfg):
    print("E6 communication + scalability")
    model, cc, R = MLP(), ClientConfig(), cfg.rounds
    comm = {"float32": [], "int8": []}
    for seed in cfg.seeds:
        hs = make_network(4, seed); common = make_common_test(seed)
        for q in (False, True):
            r = run_federation(hs, model, R, cc, seed=seed, quantize=q)
            comm["int8" if q else "float32"].append({"bytes": r["bytes_total"], **common_eval(model, r["theta"], common)})
    comm_sum = {k: {"bytes": ms([x["bytes"] for x in v]), "auc": ms([x["auc"] for x in v]),
                    "f1": ms([x["f1"] for x in v])} for k, v in comm.items()}
    comm_sum["auc_cost_of_int8"] = ms([a["auc"] - b["auc"] for a, b in zip(comm["float32"], comm["int8"])])
    comm_sum["bytes_saving_frac"] = 1 - comm_sum["int8"]["bytes"]["mean"] / comm_sum["float32"]["bytes"]["mean"]
    scale = []
    for k in cfg.scales:
        for secure in (False, True):
            secs, byts, aucs = [], [], []
            for seed in cfg.seeds:
                hs = make_network(k, seed); common = make_common_test(seed)
                t = time.time()
                r = run_federation(hs, model, cfg.scale_rounds, cc, seed=seed, secure=secure)
                secs.append(time.time() - t); byts.append(r["bytes_total"])
                aucs.append(common_eval(model, r["theta"], common)["auc"])
            scale.append({"n_hospitals": k, "secure_agg": secure, "seconds": ms(secs),
                          "seconds_per_round": ms([s / cfg.scale_rounds for s in secs]),
                          "bytes": ms(byts), "auc": ms(aucs)})
            print(f"  k={k:2d} secure={secure}: {np.mean(secs):.2f}s  {np.mean(byts)/1e6:.2f} MB")
    save("e6_communication", {
        "description": ("Bytes = simulated payload (global model down + update up per client per round; "
                        "secure-agg adds pairwise handshake bytes). Runtime is single-process simulation "
                        "on one machine, not a network benchmark."),
        "n_params": model.n_params, "rounds": R, "communication": comm_sum,
        "scalability": {"rounds": cfg.scale_rounds, "rows": scale}, "raw": comm})


# -------------------------------------------------------------------- E7
def e7_analytics(cfg):
    print("E7 consensus + drift + importance")
    model, cc, R = MLP(), ClientConfig(), cfg.rounds
    reports = []
    for seed in cfg.seeds:
        hs = make_network(4, seed)
        loc = {h.hid: train_local_only(h, model, R, cc, seed) for h in hs}
        fa = run_federation(hs, model, R, cc, seed=seed)
        thr = federated_threshold(hs, model, fa["theta"])
        rep = consensus_report(hs, model, fa["theta"], loc, thr)
        reports.append({"seed": seed, "threshold": thr, "consensus": rep,
                        "holdout": federated_holdout(hs, model, fa["theta"], thr),
                        "drift": drift_report(hs, eps=1.0, seed=seed),
                        "importance": federated_importance(hs, model, fa["theta"], seed=seed)})
    first = reports[0]
    for name, feats in first["drift"].items():
        for f, v in feats.items():
            if isinstance(v, dict):
                v["level"] = drift_level(v["psi"])
    imp_keys = first["importance"].keys()
    save("e7_analytics", {
        "description": ("Clinical Consensus Report from aggregate-only sharing (confusion counts, score "
                        "histograms, Laplace-noised binned feature histograms with eps=1 and small-cell "
                        "suppression, per-feature importance vectors)."),
        "disclaimer": DISCLAIMER,
        "verdicts": [r["consensus"]["verdict"] for r in reports],
        "consensus": first["consensus"], "holdout": first["holdout"], "threshold": first["threshold"],
        "drift": first["drift"],
        "importance": {k: ms([r["importance"][k] for r in reports]) for k in imp_keys},
        "per_seed": reports})


# -------------------------------------------------------------------- E8
def e8_ledger(cfg):
    print("E8 privacy ledger demo (limits -> budget_exhausted, persistence)")
    model, cc = MLP(), ClientConfig()
    hs = make_network(4, 0); common = make_common_test(0)
    limits = {h.hid: cfg.ledger_limit for h in hs}
    path = os.path.join(RESULTS, "ledger_demo_state.json")
    if os.path.exists(path):
        os.remove(path)
    led = PrivacyLedger(limits=limits, path=path)
    sigma = cfg.ledger_sigma
    theta, timeline, events = model.init(0), [], []
    half = cfg.ledger_rounds // 2
    reloaded_at = None
    for r in range(1, cfg.ledger_rounds + 1):
        if r == half + 1:
            # simulate a restart of the coordinator: a fresh ledger object loads the file
            before = {h.hid: led.epsilon(h.hid) for h in hs}
            led = PrivacyLedger(limits=limits, path=path)
            after = {h.hid: led.epsilon(h.hid) for h in hs}
            reloaded_at = {"round": r, "eps_before": before, "eps_after_reload": after}
        res = run_federation(hs, model, 1, cc, dp=DPConfig(sigma), ledger=led, seed=5000 + r, theta0=theta)
        if not res["history"][0].get("skipped"):
            theta = res["theta"]
        for e in res["events"]:
            events.append({**e, "round": r, "hospital_name": hs[e["hospital"]].name if "hospital" in e else None})
        timeline.append({"round": r, "auc": common_eval(model, theta, common)["auc"],
                         "participants": res["history"][0].get("participants", []),
                         "status": {h.name: led.status(h.hid) for h in hs}})
    save("e8_ledger", {
        "description": ("Each hospital has an epsilon budget. Before every round the ledger projects the "
                        "spend; a hospital whose projection exceeds its limit is blocked "
                        "(budget_exhausted). Halfway through, the ledger is reloaded from disk to show "
                        "that spend persists across restarts."),
        "sigma": sigma, "limits": {h.name: cfg.ledger_limit for h in hs}, "delta": 1e-5,
        "warn_frac": led.warn_frac, "hospitals": {h.hid: h.name for h in hs},
        "persistence_check": reloaded_at, "timeline": timeline, "events": events,
        "final": {h.name: led.status(h.hid) for h in hs}})
    led.save()
    # also seed the API's live ledger with this state
    led.path = os.path.join(RESULTS, "ledger.json")
    led.save()


# -------------------------------------------------------------------- E9
def e9_governance(cfg):
    print("E9 registry, regression rollback, Model Passport")
    model, cc, R = MLP(), ClientConfig(), cfg.rounds
    hs = make_network(4, 0); common = make_common_test(0)
    attack = AttackSpec("poison", (ATTACKER,), 5.0, start_round=R // 2)
    out = {}
    for guard in (False, True):
        reg = ModelRegistry()
        r = run_federation(hs, model, R, cc, attack=attack, seed=0, guard=guard, registry=reg,
                           eval_set=(common[1], common[2]))
        flagged = reg.flag_regressions(tol=0.10)
        rolled = reg.rollback(actor="governance-policy") if flagged else None
        cur = reg.versions[reg.current]
        out["with_guard" if guard else "no_guard"] = {
            "final_auc_before_rollback": r["history"][-1]["auc"],
            "auc_after_rollback": common_eval(model, cur["theta"], common)["auc"],
            "flagged_versions": flagged, "rolled_back_to": rolled,
            "guard_rollbacks": [e for e in r["events"] if e["event"] == "guard_rollback"],
            "versions": reg.summary(), "audit": reg.audit,
            "auc_curve": [h["auc"] for h in r["history"]]}
        if guard:
            final_reg, final_theta = reg, cur["theta"]
    thr = federated_threshold(hs, model, final_theta)
    hold = federated_holdout(hs, model, final_theta, thr)["pooled"]
    exp = {"aggregator": "fedavg+validation_guard", "rounds": R, "hospitals": [h.name for h in hs],
           "dp": None, "data": "synthetic", "federated_holdout": {k: hold[k] for k in ("acc", "f1", "recall", "specificity", "auc_binned")},
           "threshold": thr, "medfed_version": __version__}
    passport = build_passport(final_reg, final_reg.current, exp)
    ok = verify_passport(passport, final_theta)
    tampered = json.loads(json.dumps(passport, default=float))
    tampered["metrics"]["val_loss"] = tampered["metrics"]["val_loss"] * 0.5
    bad_sig = verify_passport(tampered, final_theta)
    bad_art = verify_passport(passport, final_theta + 1e-3)
    np.save(os.path.join(RESULTS, "model_current.npy"), final_theta)
    save("passport", passport)
    save("e9_governance", {
        "description": (f"Hospital {hs[ATTACKER].name} starts poisoning at round {R // 2}. Without the "
                        "validation guard the registry flags the regressed versions afterwards and rolls back; "
                        "with the guard, bad candidates are rejected before release. The passport is HMAC-signed "
                        "(symmetric; a real deployment would use asymmetric signatures)."),
        "attack": vars(attack), **out,
        "passport": passport,
        "verification": {"genuine": ok, "tampered_metrics": bad_sig, "modified_weights": bad_art}})


# ------------------------------------------------------------------- E10
def e10_calibration(cfg):
    print("E10 calibration (federated reliability diagram)")
    model, cc, R = MLP(), ClientConfig(), cfg.rounds
    out = {}
    for seed in cfg.seeds:
        hs = make_network(4, seed)
        loc = {h.hid: train_local_only(h, model, R, cc, seed) for h in hs}
        fa = run_federation(hs, model, R, cc, seed=seed)["theta"]
        dp = run_federation(hs, model, R, cc, dp=DPConfig(1.5), seed=seed)["theta"]
        pers = {h.hid: fine_tune(model, fa, h, 1, cc, seed) for h in hs}
        fns = {"local_only": lambda h: model.predict_proba(loc[h.hid], h.X_test),
               "fedavg": lambda h: model.predict_proba(fa, h.X_test),
               "dp_sigma_1.5": lambda h: model.predict_proba(dp, h.X_test),
               "personalized": lambda h: model.predict_proba(pers[h.hid], h.X_test)}
        for k, fn in fns.items():
            out.setdefault(k, []).append(federated_calibration(hs, fn))
    summary = {k: {"ece": ms([x["ece"] for x in v]),
                   "mean_predicted": np.nanmean([x["mean_predicted"] for x in v], axis=0).tolist(),
                   "observed_rate": np.nanmean([x["observed_rate"] for x in v], axis=0).tolist(),
                   "n": np.sum([x["n"] for x in v], axis=0).tolist(),
                   "ece_per_hospital": {h: ms([x["ece_per_hospital"][h] for x in v]) for h in v[0]["ece_per_hospital"]}}
               for k, v in out.items()}
    for k, v in summary.items():
        print(f"  {k}: ECE {v['ece']['mean']:.3f}")
    save("e10_calibration", {
        "description": ("Reliability diagram pooled from per-hospital bin sums (count, sum of predicted risk, "
                        "positives) on private test sets - no rows shared. ECE = expected calibration error "
                        "(lower is better). Each hospital is scored with the model it would actually use."),
        "bins": out["fedavg"][0]["bins"], "summary": summary, "per_seed": out})


# ------------------------------------------------------------------- E11
def e11_client_selection(cfg):
    print("E11 client selection: representation-aware vs random")
    model, cc = MLP(), ClientConfig()
    N, K, R = cfg.sel_hospitals, cfg.sel_k, cfg.sel_rounds
    res = {"random": [], "representation": []}
    for seed in cfg.seeds:
        hs = make_network(N, seed); common = make_common_test(seed)
        probe = RepresentationSelector(hs, seed=seed)       # only used to MEASURE cohort representativeness
        for mode in res:
            sel = RepresentationSelector(hs, seed=seed) if mode == "representation" else None
            r = run_federation(hs, model, R, cc, select_k=K, selector=sel, seed=seed,
                               eval_set=(common[1], common[2]))
            parts = [h["participants"] for h in r["history"] if not h.get("skipped")]
            counts = np.bincount(np.concatenate(parts), minlength=N)
            own = [metrics_at(model.predict_proba(r["theta"], h.X_test), h.y_test)["auc"] for h in hs]
            res[mode].append({"seed": seed, "auc": common_eval(model, r["theta"], common)["auc"],
                              "worst_hospital_auc": float(min(own)), "mean_hospital_auc": float(np.mean(own)),
                              "cohort_js": [probe.divergence(p) for p in parts],
                              "participation_counts": counts.tolist(),
                              "auc_curve": [h["auc"] for h in r["history"] if not h.get("skipped")]})
    summary = {m: {"auc": ms([x["auc"] for x in v]), "worst_hospital_auc": ms([x["worst_hospital_auc"] for x in v]),
                   "mean_cohort_js": ms([float(np.mean(x["cohort_js"])) for x in v]),
                   "participation_min_max": [int(min(min(x["participation_counts"]) for x in v)),
                                             int(max(max(x["participation_counts"]) for x in v))],
                   "auc_curve": np.mean([x["auc_curve"] for x in v], axis=0).tolist()}
               for m, v in res.items()}
    for m, v in summary.items():
        print(f"  {m}: auc {v['auc']['mean']:.3f} worst-hospital {v['worst_hospital_auc']['mean']:.3f} "
              f"cohort JS {v['mean_cohort_js']['mean']:.4f}")
    save("e11_client_selection", {
        "description": (f"{N} hospitals, {K} selected per round, {R} rounds. Representation-aware selection uses "
                        "only noisy enrolment histograms (age, outcome mix) and a staleness term; random is the "
                        "baseline. cohort JS = divergence of the selected cohort from the whole network "
                        "(lower = more representative)."),
        "config": {"hospitals": N, "k": K, "rounds": R, "seeds": cfg.seeds}, "summary": summary, "per_seed": res})


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed, short runs (for tests/CI)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--only", nargs="+", default=None, help="e.g. E1 E4")
    a = ap.parse_args()
    cfg = SimpleNamespace(
        seeds=a.seeds, rounds=20,
        sigmas=[0.5, 0.8, 1.1, 1.5, 2.0, 3.0], dp_rounds=[10, 20], eps_targets=[1, 3, 5, 8, 10],
        mia_scale=0.15, mia_epochs=10, mia_rounds=30, mia_sigmas=[1.1, 2.0],
        scales=[2, 4, 8, 16], scale_rounds=10,
        ledger_limit=10.0, ledger_sigma=1.5, ledger_rounds=24,
        sel_hospitals=16, sel_k=4, sel_rounds=30)
    if a.quick:
        cfg.seeds = [0]; cfg.rounds = 6; cfg.sigmas = [1.1, 3.0]; cfg.dp_rounds = [5]
        cfg.mia_rounds = 6; cfg.mia_sigmas = [1.1]; cfg.scales = [2, 4]; cfg.scale_rounds = 3
        cfg.ledger_rounds = 8; cfg.ledger_limit = 4.0
        cfg.sel_hospitals = 8; cfg.sel_rounds = 4
    only = {s.upper() for s in a.only} if a.only else None
    want = lambda k: only is None or k in only  # noqa: E731
    t0 = time.time()
    timings = {}

    def run(key, fn, *args):
        if want(key):
            t = time.time(); res = fn(*args); timings[key] = round(time.time() - t, 1)
            return res

    curves = run("E1", e1_baselines, cfg)
    run("E2", e2_privacy_utility, cfg)
    run("E3", e3_membership_inference, cfg)
    run("E4", e4_attack_matrix, cfg)
    run("E4B", e4b_trust_holdout, cfg)
    if want("E5"):
        if curves is None:
            curves = {}
        run("E5", e5_convergence, cfg, curves)
    run("E6", e6_communication_scalability, cfg)
    run("E7", e7_analytics, cfg)
    run("E8", e8_ledger, cfg)
    run("E9", e9_governance, cfg)
    run("E10", e10_calibration, cfg)
    run("E11", e11_client_selection, cfg)

    manifest_path = os.path.join(RESULTS, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path) and only is not None:
        with open(manifest_path) as f:
            manifest = json.load(f)
    manifest.setdefault("timings_seconds", {}).update(timings)
    manifest.update({"generated_unix": time.time(), "quick": a.quick, "seeds": cfg.seeds,
                     "medfed_version": __version__, "python": platform.python_version(),
                     "numpy": np.__version__, "data": "SYNTHETIC", "disclaimer": DISCLAIMER,
                     "files": sorted(f for f in os.listdir(RESULTS) if f.endswith(".json"))})
    save("manifest", manifest)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
