"""Build web/data.json (what the website shows) from results/*.json.

    python web/build_data.py

The website never contains hand-typed metrics: every figure in its results
sections comes from this file, which comes from the experiment outputs.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("MEDFED_RESULTS_DIR") or os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(RES, f"{name}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def r(x, d=4):
    return None if x is None else round(float(x), d)


def mstd(m, d=4):
    return None if not m or m.get("mean") is None else [r(m["mean"], d), r(m["std"], d)]


def build():
    out = {}
    man = load("manifest") or {}
    out["meta"] = {"seeds": man.get("seeds"), "disclaimer": man.get("disclaimer"), "generated": man.get("generated_unix"),
                   "timings": man.get("timings_seconds") or {}, "quick": man.get("quick")}

    e1 = load("e1_baselines")
    if e1:
        s = e1["summary"]
        out["e1"] = {"methods": {k: {"auc": mstd(v["auc"]), "f1": mstd(v["f1"])} for k, v in s.items()},
                     "gain": mstd(e1["fedavg_minus_local_auc"]),
                     "own": {h: {m: r(v[m]["auc"]["mean"]) for m in v} for h, v in e1["own_test"].items()},
                     "rounds": e1["config"]["rounds"]}
    e2 = load("e2_privacy_utility")
    if e2:
        out["e2"] = {"sweep": [{k: r(row[k]) if isinstance(row[k], float) else row[k]
                                for k in ("sigma", "rounds", "eps_max", "eps_min", "auc", "f1")} for row in e2["sweep"]],
                     "eps_by_hospital": {f"{row['sigma']}|{row['rounds']}": {h: r(v, 3) for h, v in row["eps_by_hospital"].items()}
                                         for row in e2["sweep"]},
                     "nonprivate": mstd(e2["non_private"]["auc"]), "nonprivate_rounds": e2["non_private"]["rounds"],
                     "delta": e2["delta"], "clip": e2.get("clip")}
    e3 = load("e3_membership_inference")
    if e3:
        out["e3"] = {k: {"auc": mstd(v["auc"]), "sig": v["significant_seeds"], "n": v["n_seeds"],
                         "utility": mstd(v["utility_auc"]), "eps": mstd(v["eps_max"], 2) if v.get("eps_max") else None}
                     for k, v in e3["summary"].items()}
    e4 = load("e4_attack_matrix")
    if e4:
        out["e4"] = {"defenses": e4["defenses"], "attacks": list(e4["matrix"]),
                     "auc": {a: {d: r(c["auc"]["mean"]) for d, c in row.items()} for a, row in e4["matrix"].items()},
                     "trust": {a: {d: {"det": r(row[d]["detection_rate"]["mean"]),
                                       "fp": r(row[d]["false_positive_rate"]["mean"]),
                                       "dw": r(row[d]["honest_downweight_rate"]["mean"])}
                                   for d in ("trust", "trust_v1") if d in row and "detection_rate" in row[d]}
                               for a, row in e4["matrix"].items()}}
    e4b = load("e4b_trust_holdout")
    if e4b:
        out["e4b"] = {"seeds": e4b["seeds"], "rows": [{"attack": x["attack"], "v": x["version"],
                                                       "det": r(x["detection_rate"]["mean"]) if x["detection_rate"] else None,
                                                       "dw": r(x["honest_downweight_rate"]["mean"]), "auc": r(x["auc"]["mean"])}
                                                      for x in e4b["rows"]]}
    e5 = load("e5_convergence")
    if e5:
        out["e5"] = {k: [r(x) for x in v["mean"]] for k, v in e5["auc"].items()}
    e6 = load("e6_communication")
    if e6:
        c = e6["communication"]
        out["e6"] = {"mb32": r(c["float32"]["bytes"]["mean"] / 1e6, 3), "mb8": r(c["int8"]["bytes"]["mean"] / 1e6, 3),
                     "save": r(c["bytes_saving_frac"], 3), "auc_change": r(-c["auc_cost_of_int8"]["mean"], 5),
                     "scale": [{"k": x["n_hospitals"], "secure": x["secure_agg"], "mb": r(x["bytes"]["mean"] / 1e6, 3),
                                "auc": r(x["auc"]["mean"])} for x in e6["scalability"]["rows"]]}
    e7 = load("e7_analytics")
    if e7:
        c = e7["consensus"]
        out["e7"] = {"verdicts": e7["verdicts"], "threshold": r(e7["threshold"], 3),
                     "rows": [{"h": x["hospital"], "local": r(x["local"]["auc"]), "fed": r(x["federated"]["auc"]),
                               "drecall": r(x["delta"]["recall"]), "reg": x["regression"]} for x in c["per_hospital"]],
                     "answers": c["answers"], "improved": c["improved_hospitals"], "n": c["n_hospitals"],
                     "importance": sorted(([k, r(v["mean"])] for k, v in e7["importance"].items()), key=lambda t: -t[1]),
                     "drift": {h: {f: [r(v["psi"], 3), v.get("level")] for f, v in feats.items() if isinstance(v, dict)}
                               for h, feats in e7["drift"].items()},
                     "disclaimer": e7["disclaimer"]}
    e8 = load("e8_ledger")
    if e8:
        names = list(e8["hospitals"].values())
        first = {}
        for ev in e8["events"]:
            if ev["event"] == "budget_exhausted":
                first.setdefault(ev["hospital_name"], ev["round"])
        out["e8"] = {"sigma": e8["sigma"], "limit": list(e8["limits"].values())[0], "warn": e8["warn_frac"],
                     "names": names, "eps": {n: [r(t["status"][n]["epsilon"], 3) for t in e8["timeline"]] for n in names},
                     "first_block": first, "rounds": len(e8["timeline"]),
                     "final": {n: {"eps": r(v["epsilon"], 3), "remaining": r(v["remaining"], 3), "state": v.get("state")}
                               for n, v in e8["final"].items()},
                     "reload_round": (e8["persistence_check"] or {}).get("round"),
                     "persisted": bool(e8["persistence_check"]) and all(
                         abs(e8["persistence_check"]["eps_before"][k] - e8["persistence_check"]["eps_after_reload"][k]) < 1e-9
                         for k in e8["persistence_check"]["eps_before"])}
    e9 = load("e9_governance")
    if e9:
        out["e9"] = {"start": e9["attack"]["start_round"],
                     "noguard": [r(x) for x in e9["no_guard"]["auc_curve"]], "guard": [r(x) for x in e9["with_guard"]["auc_curve"]],
                     "flagged": len(e9["no_guard"]["flagged_versions"]), "rolled_to": e9["no_guard"]["rolled_back_to"],
                     "after_rollback": r(e9["no_guard"]["auc_after_rollback"]),
                     "rejected": len(e9["with_guard"]["guard_rollbacks"]),
                     "verify": e9["verification"], "passport": {k: v for k, v in e9["passport"].items()}}
    e10 = load("e10_calibration")
    if e10:
        out["e10"] = {k: {"ece": mstd(v["ece"]), "x": [r(x, 3) for x in v["mean_predicted"]],
                          "y": [r(x, 3) for x in v["observed_rate"]]} for k, v in e10["summary"].items()}
    e11 = load("e11_client_selection")
    if e11:
        out["e11"] = {"cfg": e11["config"], **{k: {"auc": mstd(v["auc"]), "worst": mstd(v["worst_hospital_auc"]),
                                                   "js": mstd(v["mean_cohort_js"], 5), "pick": v["participation_min_max"]}
                                               for k, v in e11["summary"].items()}}
    d = load("distributed_run")
    if d:
        out["dist"] = {"nodes": len(d["nodes"]), "rounds": d["rounds"], "auc": r(d["federated_holdout"]["auc_binned"]),
                       "mb": r(d["bytes_over_http"] / 1e6, 2), "agg": d["aggregator"]}
    f = load("flower_run")
    if f:
        out["flower"] = {k: {"auc": r(v["common_test"]["auc"]),
                             "eps_opacus": r(max(v["final_epsilon"].values()), 3) if v.get("final_epsilon") else None,
                             "eps_medfed": r(max(v["epsilon_cross_check_medfed"].values()), 3)
                             if v.get("epsilon_cross_check_medfed") else None} for k, v in f["runs"].items()}
    return out


if __name__ == "__main__":
    data = build()
    path = os.path.join(ROOT, "web", "data.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path) / 1024:.1f} KB, sections: {', '.join(data)})")
